import { lazy, Suspense, type ComponentProps } from 'react';

import type { ShaderVisualizer as ShaderVisualizerComponent } from './shader-visualizer';

const LazyShaderVisualizerInner = lazy(() =>
  import('./shader-visualizer').then((mod) => ({ default: mod.ShaderVisualizer })),
);

export type ShaderVisualizerProps = ComponentProps<typeof ShaderVisualizerComponent>;

export const LazyShaderVisualizer = (props: ShaderVisualizerProps) => (
  <Suspense fallback={null}>
    <LazyShaderVisualizerInner {...props} />
  </Suspense>
);
