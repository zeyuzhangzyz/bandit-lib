# Acknowledgments

`bandit_lib` builds on ideas, code, and datasets from the following open-source projects and research groups. We gratefully acknowledge their contributions to the bandit and recommendation research community.

## Open-Source Projects

### Bandit Frameworks

| Project | Authors | Description |
|---------|---------|-------------|
| [MABWiser](https://github.com/fidelity/mabwiser) | Fidelity Labs | Scikit-learn-style multi-armed and contextual bandit policies |
| [contextualbandits](https://github.com/david-cortes/contextualbandits) | David Cortes | Python implementations of contextual bandit algorithms with scikit-learn interface |
| [Open Bandit Pipeline (zr-obp)](https://github.com/st-tech/zr-obp) | ZOZO Technologies | Off-policy evaluation and bandit algorithm library |
| [SMPyBandits](https://github.com/SMPyBandits/SMPyBandits) | Lilian Besson | Research framework for single and multi-player MAB algorithms |
| [Vowpal Wabbit](https://github.com/VowpalWabbit/vowpal_wabbit) | Microsoft / John Langford | Production-grade contextual bandit learning system |
| [banditml](https://github.com/banditml/banditml) | BanditML | Lightweight contextual bandit library for production services |
| [PyXAB](https://github.com/WilliamLwj/PyXAB) | Wenjie Li | X-Armed bandit and online blackbox optimization |
| [bandits](https://github.com/jldbc/bandits) | James Le Duc | Clean MAB algorithm implementations for education |

### Algorithm Implementations (Direct References)

| Project | Authors | Algorithm | Paper |
|---------|---------|-----------|-------|
| [LC-CLUB](https://openreview.net/forum?id=OTn4LX7KlD) | Zeyu Zhang et al. | LC-CLUB-U, LC-CLUB-L, pairwise pools, Phase-LC-CLUB-L and compass search, adapted from the authors’ reference (MIT) | Zhang et al., ICLR 2027 |
| [LOCB](https://github.com/banyikun/LOCB) | Yikun Ban et al. | LOCB | Ban & He, WWW 2021 |
| [EE-Net-ICLR-2022](https://github.com/banyikun/EE-Net-ICLR-2022) | Yikun Ban et al. | EE-Net | Ban et al., ICLR 2022 |
| [NeuralUCB](https://github.com/uclaml/NeuralUCB) | UCLA ML Lab | NeuralUCB, NeuralTS | Zhou et al., ICML 2020; Zhang et al., ICLR 2021 |
| [CNN-UCB](https://github.com/banyikun/CNN-UCB) | Yikun Ban et al. | CNN-UCB | Ban et al., 2021 |
| [KDD2021_MuFasa](https://github.com/banyikun/KDD2021_MuFasa) | Yikun Ban et al. | MuFasa | Ban et al., KDD 2021 |
| [Neural-Bandit](https://github.com/wadx2019/Neural-Bandit) | wadx2019 | NeuralUCB, NeuralTS (PyTorch) | Zhou et al., ICML 2020; Zhang et al., ICLR 2021 |
| [OnlineClusteringOfBandits](https://github.com/shuaili8/OnlineClusteringOfBandits) | Shuai Li et al. | CLUB, SCLUB | Gentile et al., ICML 2014; Li et al., IJCAI 2019 |
| [ConUCB](https://github.com/Xiaoyinggit/ConUCB) | Xiaoying Zhang et al. | ConUCB | Zhang et al., WWW 2020 |
| [ConLinUCB](https://github.com/ZhiyongWangWzy/ConLinUCB) | Zhiyong Wang et al. | ConLinUCB | Wang et al., 2023 |
| [PRB](https://github.com/jiaruzouu/PRB) | Jiaru Zou et al. | PRB | Online link prediction with bandits |

### Recommendation & Evaluation Platforms

| Project | Authors | Description |
|---------|---------|-------------|
| [LensKit (lkpy)](https://github.com/lenskit/lkpy) | Michael Ekstrand et al. | Recommendation algorithms and evaluation toolkit |
| [RecBole](https://github.com/RUCAIBox/RecBole) | RUCAIBox | Dataset schemas and general, sequential, context-aware, and knowledge-based recommendation tasks |
| [Microsoft Recommenders](https://github.com/recommenders-team/recommenders) | Microsoft | Dataset utilities and reproducible recommendation evaluation workflows |
| [DaisyRec 2.0](https://github.com/recsys-benchmark/DaisyRec-v2.0) | Zhiwei Sun et al. | Reproducible preprocessing and evaluation protocols for recommendation baselines |
| [RecSim](https://github.com/google-research/recsim) | Google Research | Configurable recommendation simulation platform |
| [EasyRL4Rec](https://github.com/chongminggao/EasyRL4Rec) | Chongming Gao et al. | RL-based recommendation framework |
| [GAR](https://github.com/zfnWong/GAR) | Zhefan Wang et al. | Graph-based recommendation |

## Datasets

| Dataset | Source | Usage in bandit_lib |
|---------|--------|-------------------|
| **MovieLens** | GroupLens Research, University of Minnesota | User/item features via SVD decomposition for real-data environment |
| **Yelp** | Yelp Dataset Challenge | User/item features for multi-user bandit experiments |
| **Last.fm HetRec 2011** | GroupLens Research / HetRec 2011 | Implicit user-artist feedback with train-only sparse factorization |
| **MNIST** | Yann LeCun et al. | Image-based context for CNN bandit agents |

The pre-processed `.npy` feature files used in this project follow the format established by the [LOCB](https://github.com/banyikun/LOCB) and [EE-Net](https://github.com/banyikun/EE-Net-ICLR-2022) projects.

## Key Papers

The algorithms implemented in this library are based on the following publications:

**Classical Bandits**
- Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW*.
- Auer, P., Cesa-Bianchi, N., & Fischer, P. (2002). Finite-time analysis of the multiarmed bandit problem. *Machine Learning*.
- Thompson, W. R. (1933). On the likelihood that one unknown probability exceeds another. *Biometrika*.

**Clustering Bandits**
- Gentile, C., Li, S., & Zappella, G. (2014). Online clustering of bandits. *ICML*.
- Li, S., Chen, W., Li, S., & Leung, K.-S. (2019). Improved algorithm on online clustering of bandits. *IJCAI*.
- Li, S., Karatzoglou, A., & Gentile, C. (2016). Collaborative filtering bandits. *NeurIPS*.
- Li, S., & Zhang, S. (2020). LOCB: Local clustering of bandits. *WWW*.

**Neural Bandits**
- Zhou, D., Li, L., & Gu, Q. (2020). Neural contextual bandits with UCB-based exploration. *ICML*.
- Ban, Y., & He, J. (2022). EE-Net: Exploitation-exploration neural network. *ICLR*.

**Non-stationary Bandits**
- Garivier, A., & Moulines, E. (2008). On upper-confidence bound policies for non-stationary bandit problems.
- Russac, Y., Vernade, C., & Cappé, O. (2020). Weighted linear bandits for non-stationary environments.
- Wu, Q., Iyer, N., & Wang, H. (2018). Learning contextual bandits in a non-stationary environment. *SIGIR*.

**Conversational Bandits**
- Zhang, X., Xie, H., Li, H., & Lui, J. C. S. (2020). Conversational contextual bandit: Algorithm and application. *WWW*.
- Wang, Z., Liu, J., Li, S., & Lui, J. C. S. (2023). Efficient explorative key-term selection strategies for conversational contextual bandits.

## Special Thanks

- **Yikun Ban** (University of Illinois) -- LOCB, EE-Net, CNN-UCB, and MuFasa reference implementations
- **Shuai Li** (Shanghai Jiao Tong University) -- CLUB, SCLUB, and the online clustering of bandits framework
- **UCLA ML Lab** (Quanquan Gu's group) -- NeuralUCB and NeuralTS reference implementations
- **Xiaoying Zhang & John C.S. Lui** (CUHK) -- ConUCB and conversational bandit research
- **GroupLens Research** -- MovieLens and Last.fm HetRec datasets
- **ZOZO Technologies** -- Open Bandit Pipeline for off-policy evaluation methodology
