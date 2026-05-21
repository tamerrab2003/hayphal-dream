# Architecture Overview

## System Design

Hyphal-Dream is built on a pipeline architecture with bio-inspired components:

```
┌─────────────────┐
│  Prompt Parser  │
│  (NL → Script)  │
└────────┬────────┘
         │
┌────────▼────────┐
│  Memory Palace  │
│ (FAISS + Keywords)
└────────┬────────┘
         │
┌────────▼────────┐
│  HyphalGraph    │
│ (Conductance)   │
└────────┬────────┘
         │
┌────────▼────────┐
│  Gene Library   │
│ (Crossover)     │
└────────┬────────┘
         │
┌────────▼────────┐
│ Sparse Diffuser │
│ (Optical Flow)  │
└────────┬────────┘
         │
┌────────▼────────┐
│  Quality Gate   │
│ (6 Dimensions)  │
└────────┬────────┘
         │
    ┌────┴────┐
    │         │
┌───▼───┐  ┌──▼────┐
│ Pass  │  │ Fail  │
│ Render│  │Fallback│
└───┬───┘  └──┬────┘
    │         │
    └────┬────┘
         │
┌────────▼────────┐
│ Dream Renderer  │
│ (Smooth + Grade)│
└─────────────────┘
```

## Data Flow

1. **Input**: Text prompt
2. **Parsing**: Decompose into scenes, extract style/motion tags
3. **Retrieval**: Search Memory Palace for matching fragments
4. **Routing**: HyphalGraph finds optimal fragment chains
5. **Recombination**: Genetic operators create new sequences
6. **Diffusion**: Sparse denoising of changed regions
7. **Validation**: Quality gate checks 6 dimensions
8. **Fallback**: Standard diffusion if quality insufficient
9. **Rendering**: Temporal smoothing, color grading, encoding
