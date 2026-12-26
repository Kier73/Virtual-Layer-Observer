# Frontier multimodal stream observer

This experiment is a controlled, synthetic multimodal observation pipeline. It is not a general speech recognizer, arbitrary-image classifier, or general video-understanding model.

## Inputs and modalities

The pipeline generates two deterministic Signal8 observations:

- **Audio:** a 256-sample, 8 kHz, 16-bit PCM WAV signal containing three modular-frequency modes and a piecewise mode transition.
- **Video:** a 32×32×48 RGB24 optical-grating stream with a piecewise temporal phase-velocity transition.

The current default cases have known transition positions. The observer is not given the transition position as its prediction; it detects the change from the stream and compares the detected result with the generator's separately retained ground truth.

## Observation and verification

For each modality, the pipeline:

1. Generates the raw signal and records its SHA-256 digest.
2. Uses integer-only Signal8 lifting to infer pre- and post-transition modes.
3. Detects the transition and records detection lag.
4. Builds an observation capsule and C11/Verilog twins.
5. Checks C11 parity against the Python reference.
6. Checks sheaf-H1 obstruction before relifting and resolution afterward.
7. Audits the Python/native path for floating-point operations.

The video observer verifies all RGB24 bytes while using a sparse two-frame stencil for its selected probes. The receipt distinguishes total bytes verified from bytes actually probed.

## Reproduce locally

From the repository root, with Python 3.10+ and a C11 compiler plus `objdump` available:

\`\`\`bash
python frontier_multimodal/multimodal_stream_observer.py
\`\`\`

The generated `frontier_multimodal_receipt.json` is the machine-readable result. The GitHub Actions workflow runs the same command, validates the key invariants and preserves the WAV/RGB24 inputs, receipt, CRN capsules and native twin sources as an artifact.

## Interpretation boundary

A `CERTIFIED` result means the declared synthetic Signal8 laws, transition detections, integer parity and structural checks passed for these generated cases. It does not establish general audio/video semantic understanding. The next research step is to parameterize the generators, build disjoint training/validation/challenge suites and test cross-modal transfer on unseen mode and transition combinations.
