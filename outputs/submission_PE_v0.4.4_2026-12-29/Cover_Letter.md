# Cover Letter

**To:** The Editor-in-Chief, *Performance Evaluation* (Elsevier)

**Subject:** Submission of the regular research article "How Budget and Checkpoint Choices Affect Federated Learning Rankings"

Dear Editor,

I am pleased to submit my manuscript, "How Budget and Checkpoint Choices Affect Federated Learning Rankings", for consideration as a regular research article in *Performance Evaluation*.

Federated learning (FL) methods are commonly compared under fixed communication-round budgets, yet real deployments and evaluation studies are constrained by elapsed time and by the checkpoint that is actually reported. My study asks how the choice of training budget and checkpoint rule affects the ranking of federated learning strategies. Using a calibrated FL simulator with real models and two standard datasets (FashionMNIST and CIFAR-10) under two label-skew levels, I systematically cross round budgets with modeled wall-clock budgets (300, 600, 1200 and 2400 modeled seconds) and cross latest-checkpoint accuracy with retrospective best accuracy. All main comparisons use five paired seeds and every trajectory extends beyond 2400 modeled seconds.

The manuscript makes three contributions. First, it provides a paired budget-and-checkpoint comparison of six strategies, including four established round-oriented baselines and a deadline-aware scheduler, DeadlineFed, used as a case study. Second, it documents where an early advantage does and does not persist: at 300 and 600 modeled seconds DeadlineFed attains the highest mean latest-checkpoint accuracy in all four settings, whereas later horizons and alternative checkpoint rules give a more nuanced picture, and individually adapted baselines can catch up. I report paired differences, rank-correlation and audit analyses rather than claiming a universal winner. Third, the manuscript supplies a supporting theory that accounts for unequal local work and persistent compression residuals under adaptive participation, together with a transparent single-host timing check in which 34 of 300 measured deadline rounds exceeded three seconds (mean absolute relative error 2.03%). I believe this combination of careful empirical evaluation, reproducible audit records, and explicit separation of modeled versus measured time fits the scope of *Performance Evaluation* well.

I confirm that this manuscript is original, has not been published previously, and is not under consideration for publication elsewhere. As the sole author, I have reviewed and approved the final manuscript and take full responsibility for its content. I declare no competing financial or non-financial interests, and this research received no specific funding. The use of AI-assisted tools is disclosed in the manuscript, including in Section 5.1 and in the declaration at the end of the paper. The training code, per-round logs, configurations, analysis scripts, and derived records are openly available in the public GitHub repository https://github.com/Ma-NiuBee/fl-wallclock and are archived on Zenodo under the concept DOI 10.5281/zenodo.25736611 (all versions) and the fixed version DOI 10.5281/zenodo.25737080 (v0.4.4).

Thank you for your consideration. I look forward to the reviewers' comments.

Sincerely,

Jinxi Zhang (sole author)
Dianchi College, Kunming, Yunnan, China
E-mail: 1713986259@qq.com
ORCID: 0009-0002-1588-1034
