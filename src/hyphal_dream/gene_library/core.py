"""
Gene Library: Genetic crossover, mutation, and selection for video genes.
"""
import numpy as np
from typing import List, Tuple, Optional
from ..types import Gene, GeneType


class GeneLibrary:
    """
    Genetic operators for video gene recombination.

    Operators:
    - Temporal crossover: Motion-aligned transition zones
    - Spatial crossover: Feathered boundary blending
    - Chromatic crossover: Histogram-matched color blending
    - Mutation: Controlled noise with generation-dependent scale
    - Selection: Tournament selection based on fitness
    """

    def __init__(self, mutation_rate: float = 0.05, crossover_rate: float = 0.8):
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.generation = 0

    def crossover(self, parent1: Gene, parent2: Gene,
                  gene_type: Optional[GeneType] = None) -> Gene:
        """
        Perform crossover between two parent genes.

        Args:
            parent1: First parent gene
            parent2: Second parent gene
            gene_type: Override gene type, or infer from parents

        Returns:
            Child gene
        """
        if np.random.random() > self.crossover_rate:
            # No crossover, return clone of fitter parent
            return Gene(
                gene_type=parent1.gene_type,
                data=parent1.data.copy(),
                fitness=parent1.fitness,
                generation=self.generation,
                parents=[parent1.gene_type.value],
            )

        gtype = gene_type or parent1.gene_type

        if gtype == GeneType.TEMPORAL:
            child_data = self._temporal_crossover(parent1.data, parent2.data)
        elif gtype == GeneType.SPATIAL:
            child_data = self._spatial_crossover(parent1.data, parent2.data)
        elif gtype == GeneType.CHROMATIC:
            child_data = self._chromatic_crossover(parent1.data, parent2.data)
        elif gtype == GeneType.MOTION:
            child_data = self._motion_crossover(parent1.data, parent2.data)
        else:
            child_data = self._uniform_crossover(parent1.data, parent2.data)

        # Fitness is weighted average with slight boost for diversity
        child_fitness = 0.6 * max(parent1.fitness, parent2.fitness) +                         0.4 * min(parent1.fitness, parent2.fitness)

        return Gene(
            gene_type=gtype,
            data=child_data,
            fitness=child_fitness,
            generation=self.generation,
            parents=[parent1.gene_type.value, parent2.gene_type.value],
        )

    def _temporal_crossover(self, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Motion-aligned transition: blend along temporal axis."""
        # Assume shape (T, H, W, C) or (T, C, H, W)
        if d1.shape != d2.shape:
            d2 = self._resize_to_match(d2, d1)

        t = d1.shape[0]
        split = np.random.randint(1, t)

        # Feathered blend at transition
        blend_width = min(5, t - split)
        result = d1.copy()

        # Direct copy after split
        result[split + blend_width:] = d2[split + blend_width:]

        # Feathered blend zone
        for i in range(blend_width):
            alpha = i / blend_width
            idx = split + i
            if idx < t:
                result[idx] = (1 - alpha) * d1[idx] + alpha * d2[idx]

        return result

    def _spatial_crossover(self, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Feathered boundary blending along spatial axis."""
        if d1.shape != d2.shape:
            d2 = self._resize_to_match(d2, d1)

        # Assume last two dims are H, W
        h, w = d1.shape[-2], d1.shape[-1]
        split_h = np.random.randint(h // 4, 3 * h // 4)

        result = d1.copy()
        blend_h = min(20, h // 10)

        # Copy below split
        result[..., split_h + blend_h:, :] = d2[..., split_h + blend_h:, :]

        # Feathered blend
        for i in range(blend_h):
            alpha = i / blend_h
            idx = split_h + i
            if idx < h:
                result[..., idx, :] = (1 - alpha) * d1[..., idx, :] + alpha * d2[..., idx, :]

        return result

    def _chromatic_crossover(self, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Histogram-matched color blending."""
        if d1.shape != d2.shape:
            d2 = self._resize_to_match(d2, d1)

        # Match histogram of d2 to d1
        d2_matched = self._histogram_match(d2, d1)

        # Blend
        alpha = np.random.uniform(0.3, 0.7)
        return (1 - alpha) * d1 + alpha * d2_matched

    def _motion_crossover(self, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Blend motion vectors/optical flow."""
        if d1.shape != d2.shape:
            d2 = self._resize_to_match(d2, d1)

        # Average motion with slight preference for stronger motion
        magnitude1 = np.linalg.norm(d1, axis=-1, keepdims=True)
        magnitude2 = np.linalg.norm(d2, axis=-1, keepdims=True)

        total = magnitude1 + magnitude2 + 1e-8
        w1 = magnitude1 / total
        w2 = magnitude2 / total

        return w1 * d1 + w2 * d2

    def _uniform_crossover(self, d1: np.ndarray, d2: np.ndarray) -> np.ndarray:
        """Random element-wise selection."""
        if d1.shape != d2.shape:
            d2 = self._resize_to_match(d2, d1)

        mask = np.random.random(d1.shape) < 0.5
        return np.where(mask, d1, d2)

    def mutate(self, gene: Gene, scale: Optional[float] = None) -> Gene:
        """
        Apply controlled mutation to a gene.

        Args:
            gene: Gene to mutate
            scale: Mutation scale (decreases with generation if not specified)
        """
        if np.random.random() > self.mutation_rate:
            return gene

        if scale is None:
            # Adaptive: decrease mutation as generations progress
            scale = 0.1 / (1 + self.generation * 0.01)

        noise = np.random.normal(0, scale, gene.data.shape)
        mutated_data = gene.data + noise

        # Clip to valid range (assume 0-1 normalized)
        mutated_data = np.clip(mutated_data, 0.0, 1.0)

        # Slight fitness penalty for mutation
        new_fitness = gene.fitness * 0.95

        return Gene(
            gene_type=gene.gene_type,
            data=mutated_data,
            fitness=new_fitness,
            generation=self.generation,
            parents=[gene.gene_type.value],
        )

    def select(self, population: List[Gene], k: int = 2) -> Gene:
        """
        Tournament selection: pick k random, return fittest.
        """
        if len(population) <= k:
            return max(population, key=lambda g: g.fitness)

        contestants = np.random.choice(population, size=k, replace=False)
        return max(contestants, key=lambda g: g.fitness)

    def evolve(self, population: List[Gene], population_size: int = 20) -> List[Gene]:
        """
        One generation of evolution: selection, crossover, mutation.
        """
        self.generation += 1
        new_population = []

        # Elitism: keep top 10%
        sorted_pop = sorted(population, key=lambda g: g.fitness, reverse=True)
        elite_count = max(1, population_size // 10)
        new_population.extend(sorted_pop[:elite_count])

        # Fill rest with crossover + mutation
        while len(new_population) < population_size:
            p1 = self.select(population)
            p2 = self.select(population)
            child = self.crossover(p1, p2)
            child = self.mutate(child)
            new_population.append(child)

        return new_population[:population_size]

    def _resize_to_match(self, arr: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Simple resize to match target shape."""
        # This is a placeholder - in production, use proper interpolation
        return arr  # Assume shapes match for now

    def _histogram_match(self, source: np.ndarray, template: np.ndarray) -> np.ndarray:
        """Match histogram of source to template."""
        # Simplified histogram matching
        src_mean, src_std = source.mean(), source.std()
        tmpl_mean, tmpl_std = template.mean(), template.std()

        if src_std == 0:
            return source

        matched = (source - src_mean) / src_std * tmpl_std + tmpl_mean
        return np.clip(matched, 0.0, 1.0)
