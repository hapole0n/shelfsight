# Weights for the YOLO command

`predict.py` reads `manifest.json` here. It names `yolo11n.pt`, which Ultralytics downloads by itself. For your own model
put a checkpoint anywhere outside git and run

```bash
SHELFSIGHT_MODEL=/path/to/best.pt SHELFSIGHT_TAXONOMY=/path/to/taxonomy.json \
uv run --extra yolo python predict.py --input /path/to/images --output predictions.json
```

Weights that were trained on the data of the competition are not published.

The small network of this repository keeps its weights in `src/shelfsight/net/tiny.npz`. They were trained only on
drawn shelves.
