import os

# Deve essere impostato PRIMA del primo import di torch (qualsiasi modulo del pacchetto).
# expandable_segments: blocchi estendibili, riduce la frammentazione dopo cicli load/unload.
# garbage_collection_threshold: l'allocator recupera blocchi inutilizzati prima di arrivare all'OOM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,garbage_collection_threshold:0.8")
