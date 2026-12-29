# Reference audit

Scope: the bibliography file (`references.bib`) of the paper; citation keys unchanged. Verification was done online on 2026-12-08.

Sources used (abbreviated below):
- CR = Crossref API `https://api.crossref.org/works/<DOI>` (or `?query.bibliographic=`)
- AX = arXiv API `http://export.arxiv.org/api/query?id_list=<id>`
- NIPS = `https://proceedings.neurips.cc/paper_files/paper/<year>/file/<hash>-Metadata.json` and Abstract pages
- CVF = `https://openaccess.thecvf.com/content/...`
- PMLR = `https://proceedings.mlr.press/v70/guo17a.html`
- DC = DataCite API

Pagination convention: IEEE Xplore / Springer pagination of the DOI record is used whenever a DOI is given. The CVF open-access PDFs use different page numbers for some papers (e.g. EfficientDet 10781-10790 on CVF vs 10778-10787 on Xplore); the previous bib mixed the two.

## A. Original 40 entries

| key | issue found | verification source | change |
|---|---|---|---|
| redmon2016yolo | no DOI | CR 10.1109/cvpr.2016.91 (pp. 779-788 OK) | added DOI |
| liu2016ssd | no DOI | CR 10.1007/978-3-319-46448-0_2 (pp. 21-37 OK) | added DOI |
| lin2017focal | pages wrong (2980-2988) | CR 10.1109/iccv.2017.324 -> pp. 2999-3007 | pages fixed, DOI added |
| ren2015faster | missing volume | NIPS Metadata.json: pp. 91-99 OK, vol. 28 | added volume |
| jocher2020yolov5 | software, no note | GitHub repo; DC 10.5281/zenodo.3908559 shows Zenodo record is a version-specific release (v7.0), so no DOI added | added `note = Software (GitHub repository)` |
| wang2023yolov7 | no DOI | CR 10.1109/cvpr52729.2023.00721 (pp. 7464-7475 OK) | added DOI |
| jocher2023yolov8 | author order / version | `https://raw.githubusercontent.com/ultralytics/ultralytics/main/CITATION.cff`: Jocher, Qiu, Chaurasia; version 8.0.0; AGPL-3.0 | author order corrected; note added (software, v8.0.0) |
| howard2017mobilenets (ref [3] area) | arXiv paper typed as `@inproceedings` with `booktitle = arXiv preprint` (no formal venue) | AX 1704.04861 (no journal_ref); DOI 10.48550/arXiv.1704.04861 | changed to `@misc`, `howpublished = arXiv preprint ...`, arXiv DOI |
| zhang2018shufflenet | no DOI | CR 10.1109/cvpr.2018.00716 (pp. 6848-6856 OK) | added DOI |
| tan2020efficientdet | pages were CVF pagination (10781-10790) | CR 10.1109/cvpr42600.2020.01079 -> 10778-10787 | pages aligned with DOI, DOI added |
| teerapittayanon2016branchynet | no DOI | CR 10.1109/icpr.2016.7900006 (pp. 2464-2469 OK) | added DOI |
| huang2018multiscale | no arXiv pointer | AX 1703.09844 (authors match); ICLR 2018 (OpenReview blocked by bot challenge, venue taken from arXiv/known record) | added `note = arXiv:1703.09844` |
| wang2018skipnet | pages 409-424 (CVF) vs Springer | CR 10.1007/978-3-030-01261-8_25 -> 420-436 | pages fixed, DOI added |
| panda2016conditional | no DOI | CR 10.3850/9783981537079_0819 (pp. 475-480 OK) | added DOI |
| li2023eenet | key says 2023, bib year 2024 (correct) | CR 10.1109/WACV57701.2024.00140 (authors, pp. 1362-1371 OK) | none (key name kept) |
| zhou2020bert | missing volume | NIPS Abstract page: vol. 33, pp. 18330-18341 | added volume |
| yin2022dvt | pages 10809-10818 are CVF, DOI record differs | CR 10.1109/cvpr52688.2022.01054 -> 10799-10808; CVF page says 10809-10818 | aligned with DOI (10799-10808), DOI added |
| han2022learning | no DOI | CR 10.1109/tpami.2021.3117837 (vol 44/11, 7436-7456 OK) | added DOI |
| hsu2025anytimeyolo (key misleading; authors Kuhse et al.) | authors OK; arXiv only, no peer-reviewed venue found | AX 2503.17497 (no journal_ref), web search (Lamarr page lists arXiv as publisher) | none; remains arXiv preprint |
| niculescu2025blankskip (ref [28]) | arXiv ID mixed with CVPRW 2026; no pages | CVF `https://openaccess.thecvf.com/content/CVPR2026W/EVW/html/Marra_BlankSkip_Early-exit_Object_Detection_onboard_Nano-drones_CVPRW_2026_paper.html`: CVPRW 2026 (Embedded Vision Workshop), pp. 3734-3743; AX 2603.28149 | removed `note = arXiv:...`; added pages 3734--3743 (pure CVPRW citation; no DOI available) |
| wang2025selfxit | key year 2025, bib year 2024 (correct) | `https://mlanthology.org/tmlr/2024/khademsohi2024tmlr-selfxit`; OpenReview blocked by bot challenge | none |
| hu2024valo | no DOI | CR 10.1109/tcad.2024.3443774 (vol 43/11, 4045-4056 OK) | added DOI |
| guo2017calibration | missing volume | PMLR v70 guo17a: pp. 1321-1330 | added volume 70 |
| jiang2018acquisition | pages wrong (784-799) | CR 10.1007/978-3-030-01264-9_48 -> 816-832 | pages fixed, DOI added |
| kuppers2020multivariate | wrong workshop pages (326-327), cites CVPRW | CR 10.1109/cvprw50498.2020.00171 -> 1322-1330 | pages fixed, DOI added |
| wu2020iou | no DOI | CR 10.1016/j.imavis.2020.103911 (vol 97, art. 103911 OK) | added DOI |
| miller2018dropout | no DOI | CR 10.1109/icra.2018.8460700 (pp. 3243-3249 OK) | added DOI |
| lakshminarayanan2017simple | missing volume; title capitalisation | NIPS Metadata: vol 30, pp. 6402-6413 | added volume, "Using" capitalised |
| tian2019fcos | pages 9627-9636 (CVF) | CR 10.1109/iccv.2019.00972 -> 9626-9635 | pages aligned with DOI, DOI added |
| goldman2019precise | pages 5227-5236 (CVF) | CR 10.1109/cvpr.2019.00537 -> 5222-5231 | pages aligned with DOI, DOI added |
| wei2022rpc | OK | CR 10.1007/s11432-022-3513-y (65/9, art. 197101) | none |
| hinton2015distilling | arXiv pointer missing | AX 1503.02531 ("NIPS 2014 Deep Learning Workshop") | added `note = arXiv:1503.02531` |
| chen2017learning | missing volume | NIPS Metadata: pp. 742-751 OK, vol 30 | added volume |
| ghiasi2019nasfpn | pages 7036-7045 (CVF) | CR 10.1109/cvpr.2019.00720 -> 7029-7038 | pages aligned with DOI, DOI added |
| xu2023damoyolo (ref [31]) | arXiv:2211.15444 but year 2023 | AX 2211.15444 v1 submitted 2022-11-23, no journal_ref, no peer-reviewed venue found | year -> 2022, arXiv DOI added (`10.48550/arXiv.2211.15444`); key kept |
| zhao2024rtdetr (ref [32]) | no DOI | CR 10.1109/cvpr52733.2024.01605 (pp. 16965-16974 OK) | added DOI |
| dai2021dynamic | pages 7373-7382 (CVF) | CR 10.1109/cvpr46437.2021.00729 -> 7369-7378; CVF page says 7373-7382 | aligned with DOI, DOI added |
| nanodet2021 (ref [19]) | software cited like a paper; no version/licence | GitHub repo: Apache-2.0, releases v0.0.1 (2020-11) ... v1.0.0 (2023-03-21) | author protected as `{RangiLyu}`, `note = Software (GitHub repository), Apache-2.0 license`; kept `@misc` |
| yu2021pppicodet (ref [13] area) | arXiv typed as `@inproceedings`, `and others` | AX 2111.00902 (15 authors, no venue) | changed to `@misc` arXiv, full 15-author list, arXiv DOI |
| ma2018shufflenetv2 | pages 116-131 (CVF) | CR 10.1007/978-3-030-01264-9_8 -> 122-138 | pages fixed, DOI added |

Notes: [3], [13], [19] correspond to MobileNets / PP-PicoDet / NanoDet in the current citation order; this was inferred, since numbering depends on the compiled citation order. MobileNets and PP-PicoDet have no formal publication venue (only arXiv), so no proceedings information could be added; they are now cited honestly as arXiv preprints with DOI. NanoDet is cited as software.

## B. New entries (all key + data verified)

| key | what | verification | citation location |
|---|---|---|---|
| lin2017fpn | FPN, CVPR 2017, pp. 936-944 | CR 10.1109/CVPR.2017.106 | II-A, III-D (scale behaviour of pyramid levels) |
| liu2018panet | PANet, CVPR 2018, pp. 8759-8768 | CR 10.1109/CVPR.2018.00913 | II-A, III-D |
| singh2018snip | SNIP, scale invariance analysis, CVPR 2018 | CR 10.1109/CVPR.2018.00377 | II-A, III-D (object scale vs. network depth/level) |
| zhu2019fsaf | FSAF, online assignment of instances to pyramid levels, CVPR 2019 | CR 10.1109/CVPR.2019.00093 | III-D (FPN level allocation) |
| cheng2023smallobject | small-object detection survey, TPAMI 45(11):13467-13488 | CR 10.1109/TPAMI.2023.3290594; AX 2207.14096 journal_ref | II-A, IV (dense small objects) |
| tong2020smallreview | small-object detection review, IVC 97:103910 | CR 10.1016/j.imavis.2020.103910 | II-A |
| reddi2020mlperf | MLPerf Inference, ISCA 2020, pp. 446-459 (46 authors listed) | CR 10.1109/ISCA45697.2020.00045 | III-I (latency measurement, single-stream batch size 1) |
| williams2009roofline | Roofline, CACM 52(4):65-76 | CR 10.1145/1498765.1498785 | III-I (memory vs. compute bound at batch size 1) |
| jacob2018quantization | integer quantization, CVPR 2018, pp. 2704-2713 | CR 10.1109/CVPR.2018.00286 | II-B, V (new alternative-baseline subsection) |
| li2017pruning | filter pruning, ICLR 2017 | AX 1608.08710 ("Published as a conference paper at ICLR 2017") | II-B, V alternative baselines |
| han2016deepcompression | Deep Compression, ICLR 2016 | AX 1510.00149 ("Published as a conference paper at ICLR 2016 (oral)") | II-B, V alternative baselines |
| bouthillier2021variance | variance in ML benchmarks, MLSys 2021 vol 3 (no page numbers published on the MLSys site) | `https://proceedings.mlsys.org/paper_files/paper/2021/hash/0184b0cd3cfb185989f858a1d9f5c1eb-Abstract.html`; AX 2103.03098 | IV, V-C (multi-seed evaluation) |
| dror2018hitchhiker | statistical significance testing, ACL 2018, pp. 1383-1392 | CR 10.18653/v1/P18-1128 | IV, V-C statistics |
| demsar2006statistical | Demsar, JMLR 7:1-30 (optional) | `https://jmlr.org/papers/v7/demsar06a.html` (meta: vol 7, 2006) | V-C statistics (optional) |
| wang2024yolov9 | YOLOv9, ECCV 2024, pp. 1-21 | CR 10.1007/978-3-031-72751-1_1 | II-A, V (modern detectors) |
| wang2024yolov10 | YOLOv10, NeurIPS 2024, vol 37, pp. 107984-108011 | CR 10.52202/079017-3429; AX 2405.14458 ("NeurIPS 2024 Camera-ready") | II-A, V |
| lee2026inputadaptive | input-adaptive early-exit YOLO-family detector, Electronics 15(11):2310 (2026) | CR 10.3390/electronics15112310 | II-C (recent early-exit detection) |
| sikic2024outofstock | retail-shelf out-of-stock detection, Sensors 24(2):693 (2024) | CR 10.3390/s24020693 | II-D (retail detection) |

RT-DETR (CVPR 2024 version) was already in the bib as `zhao2024rtdetr` (DOI now added), so it was not duplicated. EfficientDet (resolution/compound scaling) was already `tan2020efficientdet`.

## C. Wanted but not added

- Trajectory-aware adaptive inference for YOLOv8 heads (arXiv:2605.16397): arXiv-only, not peer reviewed; not added.
- YOLOv12 (arXiv:2502.12524): arXiv-only in sources checked; not added.
- Peer-reviewed 2024-2026 SKU-110K / dense retail detection papers: web and Crossref searches returned mostly repos/model cards. Only the 2024 Sensors out-of-stock paper was verifiable; no further dense-retail-specific paper added.
- Pages for Bouthillier (MLSys): not provided by the official site, left out. Cheng TPAMI: Crossref shows early-access pages, volume/issue/pages taken from the arXiv journal_ref.
- OpenReview entries (MSDNet ICLR 2018, SelfXit TMLR) could not be fetched (bot challenge); verified through arXiv/mlanthology instead.

## D. Section II-C wording check for [31], [32]

Earlier text (sections/related_work.tex line 28): "DAMO-YOLO [31] and RT-DETR [32] explore dynamic architectures but do not implement early-exit."

Problem: DAMO-YOLO (arXiv:2211.15444 abstract) uses NAS (MAE-NAS) to search a fixed backbone under a latency constraint, RepGFPN neck, ZeroHead/AlignedOTA, and distillation; the resulting network is static. RT-DETR (arXiv:2304.08069; CVPR 2024) proposes a hybrid encoder and uncertainty-minimal query selection, and states that speed can be tuned by choosing the number of decoder layers at inference without retraining, which is a deployment-time depth choice and not an input-dependent one. Neither is a "dynamic architecture" in the sense of per-input adaptive computation.

Suggested rewrite: "In the broader context of efficient detection, DAMO-YOLO~\cite{xu2023damoyolo} searches a fixed backbone under a latency budget with neural architecture search, and RT-DETR~\cite{zhao2024rtdetr} allows the number of decoder layers to be chosen at deployment time without retraining; both fix the computation budget per deployed model rather than adapting it to each input, and neither implements input-dependent early exit."
