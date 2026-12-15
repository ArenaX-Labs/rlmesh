# Third-Party Notices

RLMesh is licensed under MIT OR Apache-2.0. This file lists the third-party components of the RLMesh Python wheel and native extension whose terms ask for more than the dependency list: an acknowledgment, or a license text that must travel with every copy.

This is not a complete software bill of materials. Release wheels also include a generated CycloneDX SBOM under `rlmesh-*.dist-info/sboms/`.

## Independent JPEG Group

The native extension links `jpeg-encoder`, which implements the declared
`rlmesh.adapters.Image.jpeg_quality` round-trip from the Independent JPEG
Group's quantization and Huffman tables and is licensed
`(MIT OR Apache-2.0) AND IJG`. As the IJG terms require:

> This software is based in part on the work of the Independent JPEG Group.
