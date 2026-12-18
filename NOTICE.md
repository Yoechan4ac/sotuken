# 出典と利用条件

## ソースコード

- [rosinality/vq-vae-2-pytorch](https://github.com/rosinality/vq-vae-2-pytorch) を基にしています。上流の [LICENSE](LICENSE) 全文を同梱します。MIT（Copyright (c) 2019 Kim Seonghyeon）、PixelSNAILのMIT（Copyright (c) 2019 Xi Chen）、VQ-VAE等のApache License 2.0を含みます。
- vqvae.py、pixelsnail.py は研究用の派生ファイルです。元の著作権表示を保持し、CT画像の解像度に合わせたストライド、単一デバイスでの利用への対応などを行いました。上流が参照する [Sonnet](https://github.com/google-deepmind/sonnet) と [PixelSNAIL](https://github.com/neocxi/pixelsnail-public) の表示も各ソースに残しています。
- models.py は上記のクラスを利用し、データに基づくコードブック初期化、補助損失などを加えた研究用実装です。先行研究に由来する部分にはそれぞれの条件が適用されます。研究独自部分への包括的な再利用許諾は設定していません。

## データと重み

- alyasriy, hamdalla and AL-Huseiny, Muayed (2023). [The IQ-OTH/NCCD lung cancer dataset, Mendeley Data, V4](https://doi.org/10.17632/bhmdr45bh2.4). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). 研究では重複除外、グレースケール化、サイズ調整、振幅混合を実施しました。画像自体は配布しません。
- [RadImageNet](https://github.com/BMEII-AI/RadImageNet) の事前学習済みInceptionV3を評価に使用しました。重みや配布元のコードは同梱しません。利用時は配布元の条件を確認してください。

## 参考文献

- Razavi, van den Oord and Vinyals (2019). [Generating Diverse High-Fidelity Images with VQ-VAE-2](https://arxiv.org/abs/1906.00446).
- Chen et al. (2018). [PixelSNAIL: An Improved Autoregressive Generative Model](https://proceedings.mlr.press/v80/chen18h.html).
- Xu et al. (2021). [A Fourier-Based Framework for Domain Generalization](https://openaccess.thecvf.com/content/CVPR2021/html/Xu_A_Fourier-Based_Framework_for_Domain_Generalization_CVPR_2021_paper.html). 振幅混合の手法を参照しました。
- Friedman and Dieng (2023). [The Vendi Score](https://arxiv.org/abs/2210.02410).
- Naeem et al. (2020). [Reliable Fidelity and Diversity Metrics for Generative Models](https://proceedings.mlr.press/v119/naeem20a.html).
