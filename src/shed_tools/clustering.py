"""Node clustering: group header boxes by their visual pattern.

Ported from SHTRAG `structured_rag/ClusteringOracle.py`. The clustering logic is
unchanged; only the JSON side-output and the config class were removed.
"""
import copy
import json
from typing import Dict, List

from .features import FeatureExtractor

# Default thresholds used in the paper (ClusteringOracleConfig defaults).
THRESH_IS_CENTERED = 2.0
ROUND_FONT_SIZE = 2
THRESH_IS_UNDERLINED = 6.0
THRESH_IS_LINE = 2.0
THRESH_RECT = 0.0

LAYOUT_KEYS = {
    "left": float,
    "top": float,
    "width": float,
    "height": float,
    "page_number": int,
    "page_width": int,
    "page_height": int,
    "text": str,
    "type": str,
}


def normalize_layout(object_dicts_list: List[Dict]) -> List[Dict]:
    """Keep only the keys the clustering step understands.

    Newer Huridocs releases may add keys; the paper's inputs had exactly LAYOUT_KEYS.
    Numeric fields are coerced to the types the original code asserted.
    """
    out = []
    for o in object_dicts_list:
        d = {}
        for key, typ in LAYOUT_KEYS.items():
            if key not in o:
                raise ValueError(f"Layout object is missing key '{key}': {o}")
            v = o[key]
            if typ is float and isinstance(v, int) and not isinstance(v, bool):
                v = float(v)
            elif typ is int and isinstance(v, float) and v.is_integer():
                v = int(v)
            if not isinstance(v, typ):
                raise ValueError(f"Layout key '{key}' should be {typ.__name__}, got {type(v).__name__}")
            d[key] = v
        if d["page_number"] < 1:
            raise ValueError(f"page_number must be 1-based, got {d['page_number']}")
        out.append(d)
    return out


def cluster(pdf_path: str, object_dicts_list: List[Dict]) -> List[Dict]:
    '''
    Extract each header's visual pattern and cluster headers/list items by pattern.

    Args:
        - pdf_path: the PDF the layout was computed on
        - object_dicts_list: Huridocs layout boxes (see LAYOUT_KEYS)

    Returns the kept objects with "id", "features" and (for headers/list items) "cluster_id".
    '''
    object_dicts_list = normalize_layout(copy.deepcopy(object_dicts_list))

    feature_extractor = FeatureExtractor(
        thresh_is_centered=THRESH_IS_CENTERED,
        round_font_size=ROUND_FONT_SIZE,
        thresh_is_underlined=THRESH_IS_UNDERLINED,
        thresh_is_line=THRESH_IS_LINE,
        thresh_rect=THRESH_RECT,
    )
    feature_extractor.load_pdf_doc(pdf_path)
    try:
        new_object_dicts_list = []
        prev_header_object_id = -1
        object_id = 0

        for object_dict in object_dicts_list:
            page_number = object_dict["page_number"]
            object_type = object_dict["type"]
            if object_type == "Section header" or object_type == "Title":
                feature_extractor.load_page_and_underlines(page_number)
                feature_extractor.load_rect(
                    left=object_dict["left"],
                    top=object_dict["top"],
                    width=object_dict["width"],
                    height=object_dict["height"],
                    page_number=page_number,
                )

                object_dict["text"] = feature_extractor.extract_clean_text()

                if object_dict["text"].strip() == "":
                    continue

                feature_info = feature_extractor.extract_font_info()
                feature_info["is_centered"] = feature_extractor.is_centered()
                feature_info["is_underlined"] = feature_extractor.is_underlined()
                feature_info["is_all_cap"] = feature_extractor.is_all_cap(object_dict["text"])

                object_dict['id'] = object_id
                object_dict["features"] = feature_info
                prev_header_object_id = object_id
                object_id += 1
                new_object_dicts_list.append(object_dict)
            else:
                if object_dict["text"].strip() == "":
                    continue

                if object_type == "List item":
                    feature_info = {
                        "parent_id": prev_header_object_id,
                    }

                    object_dict["id"] = object_id
                    object_dict["features"] = feature_info
                    object_id += 1
                    new_object_dicts_list.append(object_dict)
                elif object_type != "Picture":
                    assert object_type in ["Caption", "Footnote", "Formula", "Page footer", "Page header", "Table", "Text"], object_type
                    object_dict["id"] = object_id
                    object_id += 1
                    new_object_dicts_list.append(object_dict)
                else:
                    continue

        assert list([o["id"] for o in new_object_dicts_list]) == list(range(len(new_object_dicts_list)))
        assert all([o["text"] != "" for o in new_object_dicts_list])

        # extract list types
        candid_object_dicts_list = [o for o in new_object_dicts_list if o["type"] in ["Section header", "Title", "List item"]]
        texts_list = [o["text"] for o in candid_object_dicts_list]
        list_types_list = feature_extractor.extract_list_type(texts_list)
        for object_dict, list_type in zip(candid_object_dicts_list, list_types_list):
            assert "features" in object_dict
            assert "list_type" not in object_dict["features"]
            object_dict["features"]["list"] = list_type

        # cluster
        m_feature_strings_to_cluster_id = dict()
        for object_dict in candid_object_dicts_list:
            feature_string = json.dumps(tuple(sorted(object_dict["features"].items())))
            if feature_string not in m_feature_strings_to_cluster_id:
                new_cluster_id = len(m_feature_strings_to_cluster_id)
                m_feature_strings_to_cluster_id[feature_string] = new_cluster_id
            object_dict["cluster_id"] = m_feature_strings_to_cluster_id[feature_string]
    finally:
        if feature_extractor.pdf_doc is not None:
            feature_extractor.pdf_doc.close()
        feature_extractor.reset()

    return new_object_dicts_list
