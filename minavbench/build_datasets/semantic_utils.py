import csv
import os
import pickle
from collections import defaultdict
from collections.abc import MutableMapping
from typing import Dict, Iterable, List, Optional, Set

import numpy as np

from utils import read_json, write_json


class Relationship:
    scene: str
    relation: str
    ref_object: str
    target_object: str
    ref_obj_semantic_id: int
    target_obj_semantic_id: int
    distance: float
    cov: float
    area: float
    img_ref: str
    name: str
    bb: np.ndarray


class ObjectCategoryMapping(MutableMapping):
    _mapping: Dict[str, str]

    def __init__(
        self,
        mapping_file: str="data/hm3d2mp3d_category_mapping.tsv",
        allowed_categories: Optional[Set[str]] = None,
        filter_categories: Optional[Set[str]] = None,
        coverage_meta_file: Optional[str] = None,
        frame_coverage_threshold: Optional[float] = None,
    ) -> None:

        self.count_unique_columns(mapping_file)

        hm3d2mp3d, self.raw_mapping, self.mp3d_cat_ids = self.load_categories(
            mapping_file, coverage_meta_file, frame_coverage_threshold
        )

        self._mapping = self.limit_mapping(hm3d2mp3d, allowed_categories, filter_categories)

    @staticmethod
    def count_unique_columns(mapping_file: str) -> Dict[str, int]:
        column_set = defaultdict(set)
        with open(mapping_file, "r") as tsv_file:
            tsv_reader = csv.reader(tsv_file, delimiter="\t")
            headers = next(tsv_reader) # Skip the header
            for row in tsv_reader:
                for i, value in enumerate(row):
                    column_set[headers[i]].add(value)
        column_counts = {header: len(values) for header, values in column_set.items()}
        print("Unique values in each column: ", column_counts)
        return column_counts

    @staticmethod
    def load_categories(
        mapping_file: str,
        coverage_meta_file: str,
        frame_coverage_threshold: float,
    ) -> Dict[str, str]:
        # Filter based on coverage
        coverage_metadata_dict = defaultdict(list)
        if coverage_meta_file is not None:
            file = open(coverage_meta_file, "rb")
            coverage_metadata = pickle.load(file)

            for category, coverage_meta in coverage_metadata.items():
                for frame_coverage, _, scene in coverage_meta:
                    if frame_coverage >= frame_coverage_threshold:
                        coverage_metadata_dict[category].append(frame_coverage)

        raw_mapping = dict()
        hm3d_mp3d = dict()
        mp3d_cat_ids = dict()
        threshold_filtering = 0
        nonsense_filtering = 0
        with open(mapping_file, "r") as tsv_file:
            tsv_reader = csv.reader(tsv_file, delimiter="\t")
            next(tsv_reader)  # Skip the header
            for row in tsv_reader:
                raw_cat_name = row[1]
                cat_name_hm3d = row[2]
                cat_name_mp3d = row[-1]
                cat_id_mp3d = row[-2]

                if len(coverage_metadata_dict) > 0 and len(coverage_metadata_dict[raw_cat_name]) < 1:
                    threshold_filtering += 1
                    continue

                if cat_id_mp3d != '??':
                    hm3d_mp3d[raw_cat_name] = cat_name_mp3d

                    raw_mapping[cat_name_hm3d] = {
                        "mp3d_category": cat_name_mp3d,
                        "mp3d_category_id": cat_id_mp3d,
                        "count": row[3]
                    }

                    mp3d_cat_ids[cat_name_mp3d] = cat_id_mp3d
                else:
                    nonsense_filtering += 1

        print(
            "Post filtering stats - Threshold filtering: {}, Nonsense filtering: {}, Final: {}".format(
                threshold_filtering, nonsense_filtering, len(hm3d_mp3d.keys())
            )
        )

        return hm3d_mp3d, raw_mapping, mp3d_cat_ids

    @staticmethod
    def limit_mapping(
        mapping: Dict[str, str],
        allowed_categories: Optional[Set[str]] = None,
        filter_categories: Optional[str] = None,
    ) -> Dict[str, str]:
        if filter_categories is not None:
            mapping = {k: v for k, v in mapping.items() if v not in filter_categories}

        if allowed_categories is not None:
            mapping = {k: v for k, v in mapping.items() if v in allowed_categories}

        return mapping

    def get_categories(self):
        return set(self._mapping.values())

    def __getitem__(self, key: str):
        k = self._keytransform(key)
        if k in self._mapping:
            return self._mapping[k]
        return None

    def __setitem__(self, key: str, value: str):
        self._mapping[self._keytransform(key)] = value

    def __delitem__(self, key: str):
        del self._mapping[self._keytransform(key)]

    def __iter__(self):
        return iter(self._mapping)

    def __len__(self):
        return len(self._mapping)

    def _keytransform(self, key: str):
        return key.lower()

if __name__ == "__main__":
    # allowed_categories = {
    #     "chair",
    #     "bed",
    #     "toilet",
    #     "sofa",
    #     "plant",
    #     "tv_monitor",
    # },
    allowed_categories = None
    filter_categories = {"void", "unlabeled", "??"}
    cat_map = ObjectCategoryMapping(
        mapping_file="data/hm3d2mp3d_category_mapping.tsv",
        allowed_categories=allowed_categories,
        filter_categories=filter_categories
    )
    print(cat_map.get_categories())
    print("category of `armchair`:", cat_map["armchair"])
    write_json("tmp/hm3d2mp3d_raw_category_mapping.json", cat_map._mapping)

    # s = get_hm3d_semantic_scenes(
    #     "/nethome/akutumbaka3/files/ovonproject/data/scene_data/hm3d"
    # )
    # print(s["minival"])
