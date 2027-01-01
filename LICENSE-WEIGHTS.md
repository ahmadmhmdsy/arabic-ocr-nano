# Licence of the model weights

Every weight file in `arabic_ocr_nano/weights/` (all `.safetensors`, `.onnx` and `.npz` files: the v0.3 detector, recogniser and language model, and the v0.4 `b4_*` and `m1_*` files, with the v0.5 readers in `b4_rec` and `b4_rec2`) is released under the **Creative Commons Attribution-ShareAlike 4.0 International** licence (CC BY-SA 4.0): https://creativecommons.org/licenses/by-sa/4.0/

- **What you may do:** use, modify and redistribute the weights, including commercially.
- **Conditions:** give attribution, and share modified weights under the same licence.

Text recognised by the model is not covered by this licence. Those are your outputs.

The source code is under the MIT licence (`LICENSE`).

This licence was chosen as the conservative option because the recogniser was trained on images rendered from share-alike text and, since v0.2, on scan lines labelled with share-alike Wikisource transcriptions (see `NOTICE.md`). Whether share-alike licences reach trained weights at all is legally unsettled.
