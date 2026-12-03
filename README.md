# Range

Closed-loop courses for driving policies. The plant has gravity, grip, stones, and pits. A driver only sends steer, throttle, and brake. The next state is the feedback.

Three courses: Hellas Basin (Mars, 3.71 m/s²), Underwood (forest), and Club Circuit (asphalt).

Four drivers:

- **JEPA lookahead** and **Safety gate** are scripted. They may read the heightfield.
- **Late apex** is scripted and does not look for holes.
- **Tiny VLA** is a small conv net. It sees a 32×18 onboard image plus one of two instructions (`Avoid holes`, `Send it`). It was trained by imitation on these courses. It is not Drive-JEPA and not a published VLA.

Drag the view to orbit the selected car. **Behind** looks back down the field. **Q** and **E** orbit. **Chase** snaps the camera back. With **Take the wheel**, A and D steer, W is throttle, S brakes.

## Run

```bash
npm install
npm run dev
```

Ground, rocks, and plants are [Poly Haven](https://polyhaven.com/) scans (CC0). See [public/assets/CREDITS.md](public/assets/CREDITS.md). On Mars the car is NASA/JPL's Curiosity rover. The forest truck and the circuit car are Kenney CC0 models.

Retrain the camera net with:

```bash
npx esbuild scripts/train-vla.ts --bundle --platform=node --format=esm --outfile=/tmp/train-vla.mjs
node /tmp/train-vla.mjs
```

That rewrites `src/range/vla-weights.ts`.

## Replay

**Export actions** writes steer, throttle, and brake. Replay those through this plant. Do not send poses. A policy running somewhere else should close the loop: action in, next observation out.
