English | [Polski](README.pl.md)

# ShelfSight

![A long shelf rolls by, the network puts a box and a name on the products, a rule marks the gaps, two counters go up](docs/assets/banner.webp)

[![CI](https://github.com/hapole0n/shelfsight/actions/workflows/ci.yml/badge.svg)](https://github.com/hapole0n/shelfsight/actions/workflows/ci.yml)
[![License: AGPL-3.0](https://img.shields.io/badge/license-AGPL--3.0-000080)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-008080)

ShelfSight finds products on photos of shop shelves, and the gaps between them. **The shelves are synthetic, drawn by code. No real shop was measured.**

The first version was built at Hackology II in Lublin, on the weekend of 23 May 2026 (no place won). The author of its public code is Dmytro Verheles: [dtecx/hackology2026-public](https://github.com/dtecx/hackology2026-public). His commit is the first one here, unchanged.

New since December 2026: the drawn shelves, the small network, the new way to join the tiles, the gaps and every number on this page.

On 40 drawn photos with 6029 products the small network reaches **94.5 % mAP** at IoU 0.50 (95 % interval 93.7 to 95.1). The same network gets 53.6 % when the whole photo has to fit into one input of 256 px. A method without a network, which knows only colours, gets 21.5 %.

![One photo is looked at in one input, then cut into 12 tiles, and the boxes of the tiles are joined in the old and in the new way](docs/assets/tiles.webp)

This is photo 1 of the measurement, with 375 products. One input gives 29 boxes, 12 tiles give 916 pieces. Joined as in May they leave 475 boxes, joined as now 377. Orange boxes are cut by the border of a tile. The film counts boxes, it does not say that each of them is right. For that there are the tables below.

## With and without tiles

![mAP of seven ways to look at the same photos, with intervals, and the same by height of the product](docs/assets/variants.png)

Of the 1309 products below 64 px, 518 are cut by the edge of the photo. [What is missed](#what-is-missed) counts them apart.

| What the network gets | mAP at IoU 0.50 | 95 % interval | mAP 0.50 to 0.95 | seconds per photo |
|---|---:|---:|---:|---:|
| no network, only colours | 21.5 % | 19.5 to 24.7 | 9.7 % | 0.04 |
| whole photo in one input of 256 px | 53.6 % | 42.4 to 67.5 | 25.1 % | 0.03 |
| full size, 40 tiles | 62.2 % | 51.3 to 70.6 | 29.9 % | 0.67 |
| full size, one pass | 71.2 % | 61.4 to 78.3 | 34.8 % | 0.22 |
| right size, tiles joined as in May | 92.2 % | 91.4 to 93.0 | 58.4 % | 0.16 |
| **right size, tiles joined as now** | **94.5 %** | 93.7 to 95.1 | 60.0 % | 0.18 |
| right size, one pass | 95.4 % | 94.6 to 95.9 | 60.9 % | 0.09 |

The size of the photo matters more than the tiles. The network is best when a product is about 32 px high. So a quick look at a small copy of the photo finds the usual height of a product, and then the photo is reduced, here to 30 % of its width (median).

![mAP by the height of the usual product in the picture that the network gets, best at 32 px](docs/assets/sizes.png)

Tiles do not make this network more exact. Without them, in one pass at the same size, it is 0.9 point better (0.3 to 1.5). Their use is that a photo of any size goes through an input of 256 px. After the reduction 4.7 tiles per photo were enough. The new way of joining gives 2.3 points more than the one from May (1.7 to 2.7).

Intervals come from 1000 resamples of the photos. The seconds are processor time on one thread.

## What is missed

![Share of the products that are found: whole ones, ones cut by the edge of the photo, then only the whole ones by height, hidden part, angle, light and blur](docs/assets/conditions.png)

At a score of 0.325, chosen on 8 other photos, 91 % of the products are found and 96 % of the boxes are right. The number of products on a photo is wrong by 4.1 % (median), in the worst photo by 18 %.

Products cut by the edge of the photo are the main problem: 68 % of 1443 are found, against 98 % of the 4586 whole ones. 457 of the 548 missed products are there. Among whole products the size makes no difference, only those that are more than 40 % hidden stand out, 67 % of 105. Whole products that lean and those on dark or blurred photos are found in 96 to 98 % of the cases.

![Eight errors: the true product in white, the answer of the network in red](docs/assets/errors.png)

Of 5730 boxes 5481 are right, 161 are in the wrong place, 58 have a wrong name, 24 show nothing and 6 are second boxes. The most frequent wrong name is Klunox for Miruk, 19 times: the photo cuts off the upper part of the bottle, and white over red looks like the carton.

## How it works

```mermaid
flowchart LR
    G[generator of shelves] -->|tiles of 192 px, drawn on the fly| T[training]
    G -->|photos with other seeds| P[photo 1536 x 1024]
    T --> N[small network]
    P --> S[quick look, reduction]
    S --> C[tiles of 256 px]
    C --> N
    N --> J[joining]
    J --> O[boxes and names, COCO format]
    O --> Q[gaps]
    O --> M[mAP, errors]
```

**The shelves.** [scene.py](src/shelfsight/shelves/scene.py) draws a rack from the front: boards, price tags, groups of products, gaps, products that hide each other or lean. Then the picture goes through one homography, as if the camera stood a little to the side, and gets light, blur and noise. The outline of every product goes through the same homography, so its box is exact. A test compares the box with the drawn pixels. The eight products are invented. Two bottles and two cans differ mainly in colour.

**The network.** [model.py](src/shelfsight/net/model.py) has 186 892 parameters and no anchors. For every 4 x 4 pixels it says how likely the centre of each product is there, how large the product is and how far away the exact centre lies. It saw 9000 tiles in 276 seconds of processor time, one thread, no graphics card.

![The same photo after each part of the training, the boxes get better while the error goes down](docs/assets/learning.webp)

**The gaps.** [gaps.py](src/shelfsight/inference/gaps.py) sees no pixels. It takes the boxes and looks for a free stretch between two neighbours on the same board. It reported 392 gaps, 376 of them are real, and the photos have 414. With the true boxes it finds 394 and reports no false one.

### Joining the tiles

A product at the border of a tile is cut, and its two halves come back as two boxes. The first version compared how much two boxes overlap and dropped the weaker one above 70 %. A half and the whole product overlap less than that, so both stayed.

Now two boxes are compared only in the part of the photo that both tiles see. If they agree there, they belong to the same product. A box that no tile border cuts wins. If all of them are cut, the product is larger than the overlap, and the pieces are put together.

To test this step alone, the network was replaced by perfect answers: each of the 40 tiles at full size gets the true boxes, cut at its border. All 6043 products of the 40 photos take part here, also the 14 that are more than 75 % hidden and that the tables above do not ask for. They give 14 299 pieces. The old way leaves 11 757 boxes, the new one 6035.

## What went wrong and what I changed

| Where | Mistake | Now |
|---|---|---|
| May 2026 | `enable_tiling` in the settings changed nothing, `predict.py` called YOLO directly | the setting works, `tests/test_join_tiles.py` |
| May 2026 | halves of cut products stayed as products of their own | joined by the part that both tiles see |
| May 2026 | `predict.py` loaded PyTorch and Ultralytics even when it was told to skip the model | loaded only when they are needed |
| this version | photos went in at full size. The network sees only 119 px around a point, so the boxes of products over 150 px got 64 % of the true height | the photo is reduced first, 96 % of the true height, mAP 94 % instead of 62 % |
| this version | joining compared every box with every box. With an early network this took all the memory and the system stopped the process | in small parts, a test joins 30 000 boxes in under 50 MB |
| this version | gaps were reported on boards that the photo cuts off, where nobody can know | such boards are not judged |
| this version | the first count of the misses blamed small and leaning products. Many of them were cut by the edge of the photo | cut products are counted apart, `tests/test_study.py`. Of the small whole ones 98 % are found |

## Run it

You need [uv](https://docs.astral.sh/uv/). The weights are in the repository.

```bash
git clone https://github.com/hapole0n/shelfsight
cd shelfsight
uv sync
uv run shelfsight make --out runs/shelves --count 2 --seed 1
uv run shelfsight detect --input runs/shelves/images --output runs/found.json --draw runs/drawn
uv run shelfsight check --predictions runs/found.json --input runs/shelves/images --taxonomy runs/shelves/taxonomy.json
uv run pytest
```

`runs/drawn` has the photos with boxes, `runs/found.json` is a COCO file. Photos of your own need a number as the file name, such as `000001.jpg`, but the network knows only the eight drawn products.

```bash
uv run shelfsight study                  # every number of the tables and charts, writes results.json, about 5 minutes
uv run shelfsight train --out runs/net   # 170 seconds of training, repeat the command to go on
```

A new training gives slightly different weights. The one for this page was planned for 1000 steps and shortened to 500 at step 251, [training.json](src/shelfsight/net/training.json) has the plan and the errors.

The notebook goes through one photo step by step:

```bash
uv run --extra pictures --with jupyterlab jupyter lab notebooks/one_photo.ipynb
```

The way of the first version, with a YOLO model and your own data, is still here. The files in [scripts](scripts) prepare COCO data and train, `predict.py` detects:

```bash
uv sync --extra yolo
uv run shelfsight make --out runs/large --count 1 --width 2000 --height 1300
SHELFSIGHT_ENABLE_TILING=1 uv run --extra yolo python predict.py --input runs/large/images --output runs/yolo.json
```

A photo is cut from 1600 px on its longer side or 1200 px on its shorter side. The drawn one gives 6 tiles, the sample in [examples](examples) is smaller and stays whole. This way was tried with the Ultralytics library and an untrained YOLO11 network. A trained one was not measured.

## Structure

```text
src/shelfsight/shelves/     products, scenes, export to COCO
src/shelfsight/net/         network, goals and loss, training, weights
src/shelfsight/inference/   tiles, joining, gaps, COCO files and their check
src/shelfsight/evaluation/  average precision, perfect answers, tools for YOLO models
src/shelfsight/data/        COCO to YOLO, division into training and validation
src/shelfsight/             baseline, study, command line
tests/                      87 tests, average precision is compared with pycocotools
tools/                      films and charts of this page
notebooks/                  one photo, step by step
```

## Limits

- Only drawn shelves. Real photos have reflections, thousands of products, crumpled bags and hands. The network would probably fail there, it was not tried.
- Eight products that are known in advance. A new product needs new training.
- Training and test photos come from the same generator, only the seeds differ. A real shop would give lower numbers.
- Six of the seven ways above use the same network. Another one may work best at another size.
- The data, the list of products and the results of the competition are not here, its rules forbid it. Nothing on this page was made from them.

Ideas for later: one more stage in the network, so that it sees more than 119 px, a longer training, and photos of one real shelf with permission of the shop.

## About

Hackology II, Lublin, weekend of 23 May 2026, with Dmytro Verheles, there were two of us in the team. My part was the idea, code, the slides and the talk. The commit of 26 May 2026 is Dmytro's public version, with his date and message, and his README of that day is in [docs/README_2026-05-26.md](docs/README_2026-05-26.md). Everything after it was written between 27 December 2026 and 1 January 2027, and the commits carry these dates.

The licence is AGPL-3.0, as in the first version, which chose it because of Ultralytics. Ultralytics itself is optional now. The names and labels of the products are invented. Fonts in `tools/style/fonts` are under the SIL Open Font License.

Films in full quality and the weights are in the [release](https://github.com/hapole0n/shelfsight/releases/tag/v1.0.0).

Oleh Kropyva, mail@kropyva.com
