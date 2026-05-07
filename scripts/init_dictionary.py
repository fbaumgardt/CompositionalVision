#!/usr/bin/env python3
"""Initialise the vMF visual codeword dictionary via feature clustering.

Runs one clustering pass per layer listed in ``MODEL.LAYERS``, using the
per-layer parameters from ``cfg.MODEL.LAYER_PARAMS``.
"""

from __future__ import annotations

import argparse
import logging
import os

from compnets.config import cfg, finalize_configs
from compnets.init.cluster_vmf import cluster_vmf_dictionary
from compnets.model import FeatureExtractor


def main() -> None:
    parser = argparse.ArgumentParser(description='Cluster vMF dictionary')
    parser.add_argument('--img-per-cat', type=int, default=1000)
    parser.add_argument('--samp-per-img', type=int, default=20)
    parser.add_argument('--cfg', nargs='*', default=[])
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
    )

    cfg.freeze(False)
    cfg.update_args(args.cfg)
    finalize_configs()
    device = cfg.DEVICE

    extractor = FeatureExtractor(cfg.MODEL.BACKBONE_TYPE, cfg.MODEL.LAYERS)
    extractor.to(device).eval()

    os.makedirs(str(cfg.DATA.DICT_DIR), exist_ok=True)

    for layer in cfg.MODEL.LAYERS:
        lp = cfg.MODEL.LAYER_PARAMS[layer]
        logging.getLogger(__name__).info('=== Dictionary: layer=%s ===', layer)
        cluster_vmf_dictionary(
            extractor=extractor,
            device=device,
            layer=layer,
            categories=cfg.DATA.CATEGORY_TRAIN,
            dataset=cfg.DATA.DATASET,
            data_path=str(cfg.DATA.BASE_DIR),
            vc_num=lp.vc_num,
            vmf_kappa=lp.vmf_kappa,
            dict_dir=str(cfg.DATA.DICT_DIR),
            arf=lp.arf,
            apad=lp.apad,
            offset=lp.offset,
            img_per_cat=args.img_per_cat,
            samp_size_per_img=args.samp_per_img,
        )


if __name__ == '__main__':
    main()
