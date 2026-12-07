# Data, image and model rights review — 2026-12-07

## Original source and conflicting terms

BreaKHis originates from UFPR's Vision, Robotics and Imaging laboratory in collaboration with the P&D pathology laboratory in Paraná, Brazil. The [original provider page](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) has two different statements:

- Its access section permits noncommercial research subject to acknowledging the source and citing the dataset paper.
- Its dataset-specific footer identifies BreaKHis as **CC BY 4.0**, linked directly to the Creative Commons license.

[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) permits sharing and adaptation, including commercial use, with appropriate credit, a license link, and disclosure of changes. It does not authorize implying endorsement, and privacy or other rights may still apply. The provider's two statements therefore leave a scope conflict. We have not silently replaced them with CC0, MIT, CC BY-NC, or an assumed commercial permission.

## Committed samples and screenshots

The 50 PNGs in `holdout_test_set/` were inherited from upstream; source-style names and the extraction script point to BreaKHis. The previous README referenced the [Ambarish Kaggle mirror](https://www.kaggle.com/datasets/ambarish/breakhis), but the original download receipt, source archive checksum and accepted access terms are not recorded. The mirror's dynamically rendered license could not be verified from its readable page in this review. Another mirror's CC BY notice cannot resolve the original provider's conflicting statements or establish this copy's provenance.

If CC BY 4.0 applies to these exact images, redistribution with the required attribution is permitted by that license. We have added [third-party attribution](../THIRD_PARTY_NOTICES.md). However, **unqualified redistribution clearance remains blocked** until the owner obtains authoritative clarification of the noncommercial/CC BY scope and applicability to these files, or supplies the applicable original license record. This includes screenshots containing the tissue images and external preview hosting. This is an unresolved permission question, not a conclusion that redistribution is prohibited.

The source naming scheme encodes specimen/patient identifiers. It is not evidence that names, addresses or clinical identifiers are present. The screenshots conceal the selected specimen filename with a browser CSS overlay, disclosed in capture evidence, while retaining the real image and all predictions. Existing source filenames and URLs remain in repository history and the sample index. Do not treat screenshot masking as repository de-identification.

No samples or original commits were removed, and no remote files, permissions or public hosting were changed. If clearance cannot be obtained, plan a separately reviewed release without redistributing the affected assets; deleting files only from a new commit would leave them in the preserved history. Do not rewrite history without separate authorization.

## Model artifact: separate assessment

The 24 MB `.keras` artifact is preserved byte-for-byte. The historical training code initializes MobileNetV2 with ImageNet weights and fine-tunes on BreaKHis. This review cannot prove the exact training provenance solely from that script or the archive metadata.

[Keras distributes pretrained application weights](https://keras.io/api/applications/) and its [software is Apache-2.0 licensed](https://github.com/keras-team/keras/blob/master/LICENSE). A software license alone does not establish the redistribution terms of this specific fine-tuned artifact. The [ImageNet access agreement](https://image-net.org/accessagreement) limits database access/use to research and education; it does not settle whether or how such conditions apply to downstream weights. Nor does a dataset image license automatically settle all rights in a trained model.

Before offering the saved model for download or authorizing a public inference service, obtain the owner's confirmation of model authorship, the precise pretrained-weight source and applicable terms, lawful training-data use, and the intended release license. No standalone model license or such provenance record was supplied. **Model redistribution clearance is therefore unresolved separately from sample-image clearance.** No blanket license has been added to the repository.

## Attribution prepared for review

Use the citation and source/license links in THIRD_PARTY_NOTICES.md with any authorized distribution. State that sample files were selected and filenames reorganized from the source dataset; screenshots resize/crop previews and conceal the specimen filename. The authors/providers do not endorse this project. Source clarification should specifically cover public GitHub sample redistribution, screenshots/Cloudinary previews, a career portfolio demonstration, and model downloads/public inference. No message requesting permission was sent on the owner's behalf.

## Current source-publication scope

All six new screenshots (including the purely statistical monitoring crop as a conservative choice) are excluded from every proposed new publication commit. No dataset image or model artifact differs from upstream. Original upstream assets remain reachable through all 33 preserved commits and are not described as newly licensed. This narrows the proposed change; it does not certify inherited rights or authorize copying the full history to a new public repository. Source publication should use the original repository only after the hosting-trigger checks in SOURCE_PUBLICATION.md. New asset distribution, screenshot publication and model downloads remain separate clearance questions.
