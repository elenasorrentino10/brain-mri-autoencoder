# Third-party notices

## Model architecture

The layout of the network in `src/brainrecon/model.py` (two conv layers with
batch normalisation per block, 64 to 1024 channels, two additive skip
connections in the decoder) follows the notebook of the group project
**Image-Brain-Reconstuction** by Stefano Carobene and teammates, released under
the MIT License:

```
MIT License

Copyright (c) 2023 Stefano Carobene

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Course template (not included)

The first deployment of the model used the SageMaker template of the
2023-24 machine learning course (module UFS14) at ITS Angelo Rizzoli, which is
licensed under the AGPL-3.0. **No code from that template is included here:**
the Docker image, the entrypoint, the HTTP server and the training script in
this repository were written from scratch.

## Data (not included)

No data is stored in this repository. The download script fetches public
datasets from OpenNeuro, both released under CC0:

- ds001506, *Deep Image Reconstruction*: Shen, Horikawa, Majima & Kamitani
  (2019), PLOS Computational Biology, doi:10.1371/journal.pcbi.1006633.
- ds001246, *Generic Object Decoding*: Horikawa & Kamitani (2017), Nature
  Communications 8:15037.

The geometric-shape images are re-drawn from the textual description in the
ds001506 README; they are approximations, not the original stimulus files.
The natural-image stimuli (ImageNet) are not redistributable and are not used
or included here.
