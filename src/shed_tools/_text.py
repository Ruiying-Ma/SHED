"""Text and tree helpers.

Ported verbatim from SHTRAG `structured_rag/utils.py` (logic unchanged) so that
trees built here are byte-identical to the ones used in the paper.
"""
import re
from typing import Dict, List


def max_min(list: List[int], thresh: int):
    '''
    Return the maximal item in list that is smaller than thresh. If list is empty, return 0.
    '''
    if (not isinstance(list, List)) or (not all([isinstance(l, int) for l in list])):
        raise ValueError("list must be a list of integers")
    if not isinstance(thresh, int):
        raise ValueError("thresh must be an integer")
    if thresh < 1:
        raise ValueError("thresh must be >= 1")
    if any([item < 1 for item in list]):
        raise ValueError("list must be a list of integers that are all >= 1")

    min_list = [item for item in list if item < thresh]
    if len(min_list) == 0:
        return 0

    return max(min_list)


def clean_space(text: str) -> str:
    '''
    Replace all spaces '\\s' in `text` string with " ".
    '''
    return " ".join(re.sub(r'\s', " ", text).split())


def split_text_into_sentences(delimiters, text) -> List:
    '''
    Split `text` into sentences using `delimiters`.
    '''
    regex_pattern = f"([{re.escape(''.join(delimiters))}])"
    split_parts = re.split(regex_pattern, text)
    sentences = [split_parts[i] + split_parts[i + 1] for i in range(0, len(split_parts) - 1, 2) if len((split_parts[i] + split_parts[i+1]).strip()) > 0]
    if len(split_parts) % 2 != 0 and len(split_parts[-1].strip()) > 0:
        sentences.append(split_parts[-1])
    return sentences


def split_text_into_chunks(chunk_size, text, tokenizer) -> List:
    '''
    Split `text` into sentences, then concat sentences into chunks not exceeding `chunk_size` tokens. The concatenator is "".
    '''
    sentence_delimiters = [".", "!", "?", "\n"]
    sentences = split_text_into_sentences(sentence_delimiters, text)
    n_tokens = [len(tokenizer.encode(sentence)) for sentence in sentences]

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence, token_count in zip(sentences, n_tokens):
        if len(sentence.strip()) == 0:
            continue

        if current_length + token_count <= chunk_size:
            current_chunk.append(sentence)
            current_length += token_count
        else:
            if len(current_chunk) > 0:
                chunks.append("".join(current_chunk))
            if token_count <= chunk_size:
                current_chunk = [sentence]
                current_length = token_count
            else:
                chunks.append(sentence)
                current_chunk = []
                current_length = 0

    if len(current_chunk) > 0:
        chunks.append("".join(current_chunk))

    return chunks


def get_nondummy_ancestors(nodes: List[Dict], node_id: int) -> List[int]:
    '''
    Return the list of nondummy ancestors' ids of the given nondummy node in ascending order, from root to node. -1 (fake root) is not contained.
    '''
    if not isinstance(node_id, int) or node_id < 0 or node_id >= len(nodes):
        raise ValueError(f"node_{node_id} doesn't exist")

    node = nodes[node_id]

    if int(node["id"]) != node_id:
        raise ValueError(f'''node_{node_id} and its id={int(node["id"])} doesn't match''')
    if node["is_dummy"]:
        raise ValueError(f"node_{node_id} is dummy")

    if "nondummy_parent" not in node:
        raise ValueError(f"node {node['id']} doesn't have nondummy_parent")

    cur_parent_id = node["nondummy_parent"]
    ancestors = []
    while cur_parent_id != -1:
        ancestors.append(cur_parent_id)
        cur_node = nodes[cur_parent_id]
        assert not cur_node["is_dummy"]
        cur_parent_id = cur_node["nondummy_parent"]

    assert ancestors[::-1] == sorted(ancestors)
    if len(ancestors) > 0:
        assert ancestors[0] == node["nondummy_parent"]
    return ancestors[::-1]


def get_successor_head_id(nodes, node_id, head_types):
    '''
    The first non-descendant node after `node_id` whose type is in head_types; len(nodes) if none.
    '''
    node = nodes[node_id]
    assert int(node["id"]) == node_id
    assert node["type"] in head_types
    for id in range(node_id + 1, len(nodes)):
        if nodes[id]["is_dummy"]:  # SHTRAG crashed here; dummies are never heads
            continue
        ancestors = get_nondummy_ancestors(nodes, id)
        if node_id not in ancestors and nodes[id]["type"] in head_types:
            return id
    return len(nodes)


def get_grep_successor_head_id(nodes, node_id, head_types):
    '''
    The first node after `node_id` whose type is in head_types; len(nodes) if none.
    '''
    node = nodes[node_id]
    assert int(node["id"]) == node_id
    assert node["type"] in head_types
    for id in range(node_id + 1, len(nodes)):
        if nodes[id]["is_dummy"]:  # SHTRAG crashed here; dummies are never heads
            continue
        if nodes[id]["type"] in head_types:
            return id
    return len(nodes)
