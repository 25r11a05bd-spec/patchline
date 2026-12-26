'use client';

import dynamic from 'next/dynamic';

const ParticleRays = dynamic(() => import('./ParticleRays'), {
  ssr: false,
});

export default function ParticleRaysLoader() {
  return (
    <>
      <ParticleRays />
      <div aria-hidden="true" className="auth-overlay pointer-events-none absolute inset-0 z-[1]" />
    </>
  );
}
