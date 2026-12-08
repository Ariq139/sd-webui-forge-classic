# LoRA sampling overhead

This follow-up preserves the experimental activation-space option and the
legacy route for incompatible adapters. The cache is request-scoped: built-in
adapter reads produce versioned tensors even when generation runs in inference
mode. Arbitrary unversioned extension tensors still bypass caching. Converted
adapter weights are admitted only under the existing request workspace ceiling,
charging retained transfer buffers and shared activations. A constrained batch
also requires its geometry-aware live reserve. No extra fixed VRAM reservation
or indefinite GPU adapter residency is introduced.
