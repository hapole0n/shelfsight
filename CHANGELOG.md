# Changelog

## 1.0.0, 1 January 2027

- A generator of synthetic shelves with exact boxes, eight invented products, gaps, price tags, blur and light.
- A detector without anchors with 186 892 parameters, trained on tiles that are drawn while it learns, on one processor thread.
- A new way to join the boxes of the tiles. Products cut by the border of a tile are put together.
- The photo is reduced first, until its usual product has the height that suits the network.
- Gaps on a shelf, found from the boxes.
- Average precision in numpy with intervals, a baseline that uses only colours, `shelfsight study` for the tables and charts.
- Command line `shelfsight make | train | detect | check | study`.
- `predict.py` uses the tiles when the setting asks for them and starts without loading PyTorch when the model is skipped.
- Ultralytics is optional now: `--extra yolo`.
- Removed: the check of the submission, the figures for the presentation, the placeholder for RT-DETR, empty folders, the setting `merge_iou`, which the new joining does not need, and `ensemble`, which nothing ever read.

## 0.1.0, 26 May 2026

The public version of the hackathon project by Dmytro Verheles, https://github.com/dtecx/hackology2026-public.
