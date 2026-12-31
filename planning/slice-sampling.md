# Slice sampling in our matching code

Suppose file A reads about 2 units higher than file B. That gap is a model parameter called the **offset**. Each round we use the offset to choose matches, then use those matches to draw a new offset.

**Which matches count?** All current pairs. Known links stay fixed throughout the run. Tentative links can change each round. If A’s 33 switches partners from B’s 30 to B’s 34, its observed gap changes from +3 to −1. That makes smaller offsets more plausible.

## How we draw the new offset

Hold the current links fixed. Imagine a curve showing how plausible each offset is given those pairs and our prior assumptions. That curve is the **conditional posterior**.

An analytical update derives a distribution we can draw from directly. **Slice sampling only needs a way to evaluate the curve at any proposed offset.**

A **group** contains the linked pairs we score together. In the offset example, each group is one A–B pair. In [ONS](../examples/gov_orgs_ons_model.py#L126), several pairs can belong to one company, so we score their combined employment total once.

Let $\theta$ be the proposed parameter vector, $D_g$ the data for group $g$, and $L_g$ its current links. Our [scoring function](../linkage/_sampler.c#L351) computes

$$
\mathrm{score}(\theta) =
\underbrace{\log P(\theta)}_{\text{log prior}}
+ \sum_g \underbrace{\log P(D_g \mid L_g, \theta)}_{\text{log likelihood for group }g}.
$$

The prior counts once. Each group contributes one likelihood term. Together they give the log posterior up to a constant that stays the same across guesses.

**
1. At the current offset, pick a random height uniformly between zero and the curve.
2. Draw a horizontal line there. The offsets where the curve reaches or exceeds that height form the **slice**.
3. **Find a point on the slice.** We know the current offset is on the slice, but we don’t know its edges. Our [sampler](../linkage/_sampler.c#L386) uses a standard slice sampling method called *stepping out and shrinking*.
   - **Step out.** Start with a short interval containing the current offset. Move each end outward in fixed steps until the curve drops to or below the line or the step limit is reached.
   - **Draw and shrink.** Draw uniformly from that interval, which can extend beyond the slice. If the curve at the drawn offset reaches the line or higher, accept it. If it falls below the line, replace the endpoint on that side of the current offset with the rejected draw and try again.

If we accept 1.5, we set `theta[0] = 1.5`. That replaces 2 and guides the next round of matching.

me:
so we have a curve that is the distribution of a model parameter's value across current links.**
intuition: current frequency of the current selected parameter value determines where horizontal line from #2 is drawn--for a normal distribution, a low frequency value is likelier to have horizontal line that is lower, and therefore a larger slice. So essentially our picking slice is larger for infrequent current ones, so we can explore, and smaller for frequent current ones, so we can exploit. 
drawing and shrinking is what allows slice bounds (in the value of the parameter) to be found (since we only know its density/frequency)
