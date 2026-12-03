# Related work and project positioning

These notes support the methods/discussion contribution to the progress report.
They are not a claim that published scores are comparable with our split.

1. **Scheirer et al. (2013), Toward Open Set Recognition.** Establishes the
   distinction between recognizing trained categories and controlling decisions
   for unfamiliar inputs. Our study uses this problem setting but does not
   implement its SVM-based method. [Author-hosted paper](https://www.wjscheirer.com/papers/wjs_tpami2013_openset.pdf)

2. **Jackson and Mudholkar (1979), Control Procedures for Residuals Associated
   With Principal Component Analysis.** Studies PCA residuals as diagnostics
   for observations that are poorly represented by a retained subspace. Our
   score is mean squared standardized-band reconstruction error. We calibrate
   empirical thresholds on known validation pixels rather than implementing
   their distributional control-limit procedure. [Paper](https://www.stat.cmu.edu/technometrics/70-79/VOL-21-03/v2103341.pdf)

3. **Reed and Yu (1990), Adaptive Multiple-Band CFAR Detection of an Optical
   Pattern with Unknown Spectral Distribution.** Provides the classical RX
   reference for multispectral anomaly detection. Our implementation is a
   global squared-Mahalanobis baseline learned from budgeted known pixels,
   with regularized covariance and empirical validation calibration. It is
   not an exact reproduction of the original CFAR procedure. The publisher
   full text was not accessible during this check; the bibliographic record
   and DOI are provided for team review. [Publisher record](https://ieeexplore.ieee.org/document/60107/)

4. **Ledoit and Wolf (2004), A Well-Conditioned Estimator for Large-Dimensional
   Covariance Matrices.** Motivates covariance shrinkage when dimensionality
   is large relative to sample size. At the smallest budget we have only
   80 known training pixels for 103 bands. We use scikit-learn's LedoitWolf
   estimator plus a small relative diagonal ridge, not an unregularized
   inverse sample covariance. [Author-hosted paper](https://www.ledoit.net/Well-conditioned2004.pdf)

5. **Pal et al. (2022), Few-Shot Open-Set Recognition of Hyperspectral Images
   with Outlier Calibration Network.** Directly addresses scarce labels and
   unknown HSI categories using a learned calibration network and spectral-
   spatial feature extraction. Our experiment instead isolates inexpensive
   spectral-only classical scores under a fixed spatial protocol. Its reported
   results should not be compared numerically with ours without matching its
   meta-learning protocol and datasets. [CVF paper](https://openaccess.thecvf.com/content/WACV2022/papers/Pal_Few-Shot_Open-Set_Recognition_of_Hyperspectral_Images_With_Outlier_Calibration_Network_WACV_2022_paper.pdf)

6. **Tang et al. (2025), Dual-Branch Hyperspectral Open-Set Classification with
   Reconstruction--Prototype Fusion for Satellite IoT Perception.** Combines
   reconstruction and prototype information in a deep HSI model. Therefore,
   combining these kinds of evidence must not be presented as a novel idea.
   Our narrower contribution is a controlled comparison of fixed classical
   scores across withheld classes and budgets, including negative fusion
   results. [Publisher paper](https://www.mdpi.com/2072-4292/17/22/3722)

The accompanying BibTeX file records titles, authors, years and persistent
links. The paragraphs above are paraphrases. Team members should review the
papers and citation choices before incorporating them into the final report.
