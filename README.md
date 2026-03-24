# PANet, ENVSOFT 2025</a> </p>

- Paper: [A novel salient object detection network for burned area segmentation in high-resolution remote sensing images](https://www.sciencedirect.com/science/article/pii/S1364815225003135)

## Abstract

Burned area segmentation (BAS) in remote sensing images (RSIs) is critical for forest fire monitoring, as it helps locate and extract damaged areas, providing a scientific basis for post-disaster recovery. However, existing BAS methods underperform on high-resolution RSIs due to diluted location information and blurred edges during sampling. To this, we propose PANet, a novel salient object detection (SOD) network designed for BAS in high-resolution RSIs. PANet introduces two key modules: Path Aggregation Decoder (PAD) and Progressive Multi-level Aggregation Predictor (PMAP). PAD integrates multi-level features for richer semantics, using detail feature flow to enhance edge quality and refined location feature flow to improve spatial accuracy. PMAP progressively fuses features from PAD to predict saliency maps, leveraging higher-level features to complement lower-level ones. We also constructed a new dataset for high-resolution BAS. Experiments on two BAS datasets show that PANet outperforms state-of-the-art methods. Code is available at: https://github.com/Voruarn/PANet.

## Related Works
[Dual backbone interaction network for burned area segmentation in optical remote sensing images ](https://github.com/Voruarn/DBINet), IEEE GRSL 2024.

[Burned Area Segmentation in Optical Remote Sensing Images Driven by U-Shaped Multistage Masked Autoencoder ](https://github.com/Voruarn/DCNet), IEEE JSTARS 2024.

[Controllable diffusion generated dataset and hybrid CNN–Mamba network for burned area segmentation ](https://github.com/Voruarn/HCM), ADVEI 2025.

```
## 📎 Citation

If you find the code helpful in your research or work, please cite the following paper(s).

@article{FU2025106629,
    title = {A novel salient object detection network for burned area segmentation in high-resolution remote sensing images},
    journal = {Environmental Modelling & Software},
    volume = {193},
    pages = {106629},
    year = {2025},
    issn = {1364-8152},
    author = {Yuxiang Fu and Wei Fang},
  }
```
