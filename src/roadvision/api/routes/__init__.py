"""HTTP handlers. Plain `def` on purpose: FastAPI runs those in a thread pool, so blocking work
such as inference and file writes cannot stall the event loop."""
