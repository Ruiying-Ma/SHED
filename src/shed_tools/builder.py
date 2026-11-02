"""SHT assembly (the SHED tree, `mode=None`), skeleton only.

`SHTBuilder.build` is ported verbatim from SHTRAG `structured_rag/SHTBuilder.py`
with the `deep`/`wide` ablation modes, summaries, and embeddings removed. The
output dict is identical to SHTRAG's `sht_skeleton/*.json` files.

`build_from_levels` is new: it builds the same tree format from sources whose
heading levels are explicit (PDF bookmarks, Markdown/HTML/DOCX headings).
"""
import re
from typing import Dict, List, Tuple

import tiktoken
from anytree import AnyNode, RenderTree

from ._text import split_text_into_sentences, split_text_into_chunks

# Paper defaults (SHTRAG `run_shed.py`): chunk_size=100, summary_len=100.
CHUNK_SIZE = 100
SUMMARY_LEN = 100


class SHTBuilder:
    def __init__(self, chunk_size: int = CHUNK_SIZE, summary_len: int = SUMMARY_LEN):
        if (not isinstance(chunk_size, int)) or (chunk_size <= 0):
            raise ValueError(f"chunk_size must be a positive integer, but you give {chunk_size}")
        if (not isinstance(summary_len, int)) or (summary_len <= 0):
            raise ValueError(f"summary_len must be a positive integer, but you give {summary_len}")
        self.chunk_size = chunk_size
        # Only used for `estimated_cost`, kept so trees match SHTRAG byte-for-byte.
        self.summary_len = summary_len
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        self.tree = None

    def reset(self):
        self.tree = None

    def _create_node(self, id: int, type: str, parent: int, heading: str, texts: List[str], info: Dict) -> Dict:
        '''
        Create a non-dummy node:
        ```
        {
            "is_dummy": False,
            "id": int,                 # 0-based, preorder
            "type": str,               # "head" (headers/titles), "list" (list items), "text" (chunks)
            "parent": int,             # -1 if none
            "children": List[int],
            "nondummy_parent": int,
            "nondummy_children": List[int],
            "heading": str,            # empty for text nodes
            "texts": List[str],        # [""] for head/list nodes in a skeleton; chunks for text nodes
            "embeddings": Dict,        # all None in a skeleton
            "info": Dict,              # visual features + cluster_id (head/list only)
        }
        ```
        '''
        if not isinstance(id, int):
            raise ValueError("id must be an integer")

        if not isinstance(type, str) or not type in ["head", "list", "text"]:
            raise ValueError("type must be one of 'head', 'list', 'text'")

        if not isinstance(parent, int):
            raise ValueError("parent must be an integer")

        if not isinstance(heading, str):
            raise ValueError("heading must be a string")
        elif heading == "":
            if type != "text":
                raise ValueError("only text-type nodes can have empty heading")
        else:
            if type == "text":
                raise ValueError("text-type nodes must have empty heading")

        if not isinstance(texts, List):
            raise ValueError("texts must be a list")
        elif len(texts) > 0:
            if not all([isinstance(t, str) for t in texts]):
                raise ValueError("texts must be a list of string")
            if type != "text" and len(texts) > 1:
                raise ValueError("head-/list-type nodes cannot have more than 1 item in texts")
        else:
            if type == "text":
                raise ValueError("text-type nodes' texts must be non-empty")

        node = {
            "is_dummy": False,
            "id": id,
            "type": type,
            "parent": parent,
            "children": [],
            "heading": heading,
            "texts": texts,
        }

        if type == "head" or type == "list":
            if info is None:
                raise ValueError("head-/list-type nodes' info cannot be None")

            node["embeddings"] = {
                "heading": None,
                "texts": None,
                "hybrid": None,
            }
            node["info"] = info
        else:
            assert type == "text"
            if info is not None:
                raise ValueError("text-type nodes' info must be None")
            node["embeddings"] = {
                "texts": None,
                "hybrid": None,
            }

        return node

    def _create_dummy(self, id: int, parent: int) -> Dict:
        if not isinstance(id, int):
            raise ValueError("id must be an integer")

        if not isinstance(parent, int):
            raise ValueError("parent must be an integer")

        return {
            "is_dummy": True,
            "id": id,
            "parent": parent,
            "children": [],
        }

    def _update_parent(self, node_id, parent_id, nodes):
        if parent_id == -1:
            return
        assert parent_id < len(nodes)
        parent_node = nodes[parent_id]
        assert parent_node["id"] == parent_id
        children = parent_node["children"]
        assert node_id not in children
        children.append(node_id)
        assert all([c <= node_id for c in children])

    def _place_node(self, pre_node: Dict, rpath: List[int], m_cluster_to_height: Dict, nodes: List) -> int:
        '''
        SHTgen (local-first). Place a head/list node on the rightmost path.
        '''
        assert pre_node["type"] in ["head", "list"]
        if len(rpath) > 1:
            assert set([nodes[i]["type"] for i in rpath[1:] if not nodes[i]["is_dummy"]]) == set([pre_node["type"]])
        assert len(rpath) > 0
        assert sorted(rpath) == rpath

        pre_node_cluster = pre_node["info"]["cluster_id"]
        if pre_node_cluster not in m_cluster_to_height:
            # new cluster, append node to rpath
            node = self._create_node(
                id=len(nodes),
                type=pre_node["type"],
                parent=rpath[-1],
                heading=pre_node["heading"],
                texts=[""],
                info=pre_node["info"],
            )

            m_cluster_to_height[pre_node_cluster] = len(rpath) - 1
            rpath.append(node["id"])
            nodes.append(node)
        else:
            height = m_cluster_to_height[pre_node_cluster]
            while len(rpath) < height + 1:
                dummy_node = self._create_dummy(
                    id=len(nodes),
                    parent=rpath[-1],
                )

                rpath.append(dummy_node["id"])
                nodes.append(dummy_node)
                self._update_parent(node_id=dummy_node["id"], parent_id=dummy_node["parent"], nodes=nodes)

            node = self._create_node(
                id=len(nodes),
                type=pre_node["type"],
                parent=rpath[height],
                heading=pre_node["heading"],
                texts=[""],
                info=pre_node["info"],
            )

            rpath[:] = rpath[:(height+1)]
            rpath.append(node["id"])
            nodes.append(node)

        self._update_parent(node_id=node["id"], parent_id=node["parent"], nodes=nodes)

        return node["id"]

    def build(self, object_dicts_list: List[Dict]) -> Dict:
        '''
        Build the SHED tree from clustered layout objects (output of `clustering.cluster`).

        Returns (and stores in self.tree):
            - nodes (List[Dict]): SHT nodes in preorder
            - m_height_to_ids_list (Dict): node height -> node ids. -1 is the fake root.
            - m_id_to_height (Dict): node id -> height. -1 is the fake root.
            - full_text (str): joined by \\n\\n
            - estimated_cost (Dict): input_tokens, output_tokens
        '''
        self.reset()

        pre_nodes_list = []
        for object_dict in object_dicts_list:
            object_type = object_dict["type"]
            assert object_dict["text"] != ""
            if object_type == "Section header" or object_type == "Title":
                pre_node = {
                    "id": len(pre_nodes_list),
                    "type": "head",
                    "heading": object_dict["text"],
                    "info": {
                        "features": object_dict["features"],
                        "cluster_id": object_dict["cluster_id"]
                    }
                }
                pre_nodes_list.append(pre_node)
            elif object_type == "List item":
                full_text = object_dict["text"]
                subsent_delimiters = [".", "!", "?", "\n", ",", ";", ":"]
                subsentences = split_text_into_sentences(subsent_delimiters, full_text)
                heading = subsentences[0]
                prev_subsentence_id = 0
                while prev_subsentence_id + 1 < len(subsentences) and len(self.tokenizer.encode(heading + subsentences[prev_subsentence_id + 1])) < 20:
                    heading += subsentences[prev_subsentence_id + 1]
                    prev_subsentence_id += 1
                assert subsentences[prev_subsentence_id] in full_text and subsentences[prev_subsentence_id] in heading
                pre_node = {
                    "id": len(pre_nodes_list),
                    "type": "list",
                    "heading": heading,
                    "info": {
                        "features": object_dict["features"],
                        "cluster_id": object_dict["cluster_id"]
                    }
                }
                pre_nodes_list.append(pre_node)
                remain_text_starter = full_text.find(subsentences[prev_subsentence_id])
                assert remain_text_starter != -1
                remain_text = full_text[remain_text_starter + len(subsentences[prev_subsentence_id]):]
                if remain_text.strip() != "":
                    new_pre_node = {
                        "id": len(pre_nodes_list),
                        "type": "text",
                        "text": remain_text,
                    }
                    pre_nodes_list.append(new_pre_node)
            else:
                assert object_type in ["Caption", "Footnote", "Formula", "Page footer", "Page header", "Table", "Text"]
                if len(pre_nodes_list) == 0 or pre_nodes_list[-1]["type"] != "text":
                    pre_node = {
                        "id": len(pre_nodes_list),
                        "type": "text",
                        "text": object_dict["text"]
                    }
                    pre_nodes_list.append(pre_node)
                else:
                    last_pre_node = pre_nodes_list[-1]
                    if last_pre_node["type"] == "text":
                        last_pre_node["text"] += "\n\n" + object_dict["text"]

        assert [n["id"] for n in pre_nodes_list] == list(range(len(pre_nodes_list)))
        for pre_node in pre_nodes_list:
            if pre_node["type"] == "text":
                id = pre_node["id"]
                if id - 1 >= 0:
                    assert pre_nodes_list[id - 1]["type"] != "text"
                if id + 1 < len(pre_nodes_list):
                    assert pre_nodes_list[id + 1]["type"] != "text"

        # build the initial tree
        nodes = []
        m_cluster_to_height_global = dict()
        m_cluster_to_height_local = dict()
        prev_head_or_list_id = -1
        rpath_global = [-1]
        rpath_local = [-1]
        for pre_node in pre_nodes_list:
            pre_node_type = pre_node["type"]
            assert pre_node_type in ["head", "text", "list"]
            if pre_node_type == "head":
                new_node_id = self._place_node(
                    pre_node=pre_node,
                    rpath=rpath_global,
                    m_cluster_to_height=m_cluster_to_height_global,
                    nodes=nodes,
                )
                prev_head_or_list_id = new_node_id
                # local-first: list items are clustered within their header
                m_cluster_to_height_local = dict()
                rpath_local = [new_node_id]
            elif pre_node_type == "list":
                new_node_id = self._place_node(
                    pre_node=pre_node,
                    rpath=rpath_local,
                    m_cluster_to_height=m_cluster_to_height_local,
                    nodes=nodes,
                )
                prev_head_or_list_id = new_node_id
            else:
                assert pre_node_type == "text"
                new_node = self._create_node(
                    id=len(nodes),
                    type="text",
                    parent=prev_head_or_list_id,
                    heading="",
                    texts=split_text_into_chunks(self.chunk_size, pre_node["text"], self.tokenizer),
                    info=None,
                )
                nodes.append(new_node)
                self._update_parent(node_id=new_node["id"], parent_id=prev_head_or_list_id, nodes=nodes)

        self._finalize(nodes)
        return self.tree

    def build_from_levels(self, sections: List[Tuple[int, str, str]], preamble: str = "", source: str = "levels") -> Dict:
        '''
        Build a tree from headings with explicit levels.

        Args:
            - sections: [(level, heading, text)] in document order; level >= 1, smaller = higher.
              `text` is the body between this heading and the next one.
            - preamble: text before the first heading
            - source: recorded in each head node's info.features
        '''
        self.reset()
        nodes: List[Dict] = []
        # stack of (level, node_id) for open ancestors
        stack: List[Tuple[int, int]] = []

        def add_text(text: str, parent: int):
            if text.strip() == "":
                return
            # Chunk paragraph by paragraph so paragraph breaks survive as chunk boundaries
            # (the paper's chunker drops newline-only "sentences").
            chunks = []
            for para in re.split(r"\n\s*\n", text):
                if para.strip():
                    chunks += split_text_into_chunks(self.chunk_size, para.strip(), self.tokenizer)
            if not chunks:
                return
            node = self._create_node(id=len(nodes), type="text", parent=parent, heading="", texts=chunks, info=None)
            nodes.append(node)
            self._update_parent(node_id=node["id"], parent_id=parent, nodes=nodes)

        add_text(preamble, -1)
        for level, heading, text in sections:
            heading = " ".join(heading.split())
            if heading == "":
                # no heading text: keep the body with the previous section
                add_text(text, stack[-1][1] if stack else -1)
                continue
            level = max(1, int(level))
            while stack and stack[-1][0] >= level:
                stack.pop()
            parent = stack[-1][1] if stack else -1
            node = self._create_node(
                id=len(nodes),
                type="head",
                parent=parent,
                heading=heading,
                texts=[""],
                info={"features": {"source": source, "level": level}, "cluster_id": level},
            )
            nodes.append(node)
            self._update_parent(node_id=node["id"], parent_id=parent, nodes=nodes)
            stack.append((level, node["id"]))
            add_text(text, node["id"])

        self._finalize(nodes)
        return self.tree

    def _finalize(self, nodes: List[Dict]):
        '''Compute tree metadata, nondummy relations, and run the consistency checks.'''
        m_height_to_ids_list = dict()
        m_id_to_height = dict()
        full_text = ""

        m_id_to_height[-1] = -1
        m_height_to_ids_list[-1] = [-1]
        for node in nodes:
            height = m_id_to_height[node["parent"]] + 1
            m_id_to_height[node["id"]] = height
            if height not in m_height_to_ids_list:
                m_height_to_ids_list[height] = list()
            m_height_to_ids_list[height].append(node["id"])
            if not node["is_dummy"]:
                if node["type"] == "head" or node["type"] == "list":
                    full_text += node["heading"]
                    full_text += "\n\n"
                else:
                    full_text += "\n\n".join(node["texts"])
                    if full_text != "":
                        full_text += "\n\n"

        assert self.tree is None
        assert all([sorted(l) == l for l in m_height_to_ids_list.values()])
        self.tree = {
            "nodes": nodes,
            "m_height_to_ids_list": {str(k): v for k, v in m_height_to_ids_list.items()},
            "m_id_to_height": {str(k): v for k, v in m_id_to_height.items()},
            "full_text": full_text,
        }

        self._estimate_cost()
        self._add_nondummy_parent()
        self._add_nondummy_children()
        self.check()

    def _check_tree_building(self, nodes: List[Dict]):
        assert list([n["id"] for n in nodes]) == list(range(len(nodes)))
        # check preorder
        root = AnyNode(text="ROOT", id=-1)
        vis_node = {-1: root}
        for node in nodes:
            assert node["parent"] in vis_node
            vis_node[node["id"]] = AnyNode(id=node["id"], parent=vis_node[node["parent"]])
        id = -1
        for _, _, node in RenderTree(node=root, maxlevel=900):
            assert node.id == id
            id += 1
        # check children
        assert all([n["children"] == sorted(n["children"]) for n in nodes])
        assert all([len(n["children"]) == 0 for n in nodes if (not n["is_dummy"]) and (n["type"] == "text")])
        assert all([len(n["children"]) > 0 for n in nodes if n["is_dummy"]])
        for node in nodes:
            parent_id = node["parent"]
            assert parent_id >= -1 and parent_id < len(nodes)
            if parent_id != -1:
                assert node["id"] in nodes[parent_id]["children"]
            for child_id in node["children"]:
                assert child_id >= 0 and child_id < len(nodes)
                assert nodes[child_id]["parent"] == node["id"]
        for node in nodes:
            if node["is_dummy"]:
                continue
            if node["type"] == "text":
                assert node["heading"] == ""
                assert len(node["texts"]) > 0
            else:
                assert node["heading"] != ""
                assert len(node["texts"]) == 1

    def _estimate_cost(self):
        '''
        Estimated LLM cost of summarizing this tree (kept for format compatibility).
        '''
        input_tokens = 0
        output_tokens = 0
        for node in self.tree["nodes"]:
            if node["is_dummy"]:
                continue
            if node["type"] == "text":
                tokens = len(self.tokenizer.encode("\n\n".join(node["texts"]) + "\n\n"))
            else:
                tokens = len(self.tokenizer.encode(node["heading"] + "\n\n")) + self.summary_len

            if node["parent"] != -1:
                input_tokens += tokens
            if len(node["children"]) > 0:
                output_tokens += tokens

        self.tree["estimated_cost"] = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        }

    def _add_nondummy_parent(self):
        # Iterative version of SHTRAG's recursive helper (same result, no recursion limit).
        nodes = self.tree["nodes"]
        for node in nodes:
            if node["parent"] == -1:
                node["nondummy_parent"] = -1
                continue
            parent_node = nodes[node["parent"]]
            if parent_node["is_dummy"]:
                # nodes are in preorder, so the dummy parent is already resolved
                node["nondummy_parent"] = parent_node["nondummy_parent"]
            else:
                node["nondummy_parent"] = parent_node["id"]

    def _add_nondummy_children(self):
        # Children always have larger ids, so resolve in reverse preorder.
        nodes = self.tree["nodes"]
        resolved: Dict[int, List[int]] = {}
        for node in reversed(nodes):
            nondummy_children = []
            for child_id in node["children"]:
                if not nodes[child_id]["is_dummy"]:
                    nondummy_children.append(child_id)
                else:
                    nondummy_children += resolved[child_id]
            assert sorted(nondummy_children) == nondummy_children
            resolved[node["id"]] = nondummy_children
        for node in nodes:
            node["nondummy_children"] = resolved[node["id"]]

    def _check_nondummy_relations(self):
        for node in self.tree["nodes"]:
            assert "nondummy_parent" in node and "nondummy_children" in node
            if node["nondummy_parent"] != -1:
                assert not self.tree["nodes"][node["nondummy_parent"]]["is_dummy"]
                if not node["is_dummy"]:
                    assert node["id"] in self.tree["nodes"][node["nondummy_parent"]]["nondummy_children"]

            for nondummy_child_id in node["nondummy_children"]:
                assert not self.tree["nodes"][nondummy_child_id]["is_dummy"]
                if not node["is_dummy"]:
                    assert self.tree["nodes"][nondummy_child_id]["nondummy_parent"] == node["id"]

    def check(self):
        if self.tree is None:
            raise ValueError("self.tree doesn't exist")
        self._check_tree_building(self.tree["nodes"])
        self._check_nondummy_relations()


def build_sht(clustered_objects: List[Dict], chunk_size: int = CHUNK_SIZE) -> Dict:
    """Build the SHED tree from clustered layout objects."""
    return SHTBuilder(chunk_size=chunk_size).build(clustered_objects)


def build_sht_from_levels(sections: List[Tuple[int, str, str]], preamble: str = "", source: str = "levels",
                          chunk_size: int = CHUNK_SIZE) -> Dict:
    """Build a tree from headings with explicit levels (bookmarks, Markdown, HTML, DOCX)."""
    return SHTBuilder(chunk_size=chunk_size).build_from_levels(sections, preamble=preamble, source=source)
