import { useId } from "react";

export default function Logo({ size = 34 }: { size?: number }) {
  // Logo renders more than once per page (header, footer, report cover), so
  // the gradient/mask ids must be unique per instance or every copy after the
  // first resolves url(#...) against the first one's defs.
  const uid = useId();
  const accentId = `qf-accent-${uid}`;
  const maskId = `qf-node-gaps-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 512 512"
      fill="none"
      aria-hidden="true"
      className="logo-mark"
    >
      <defs>
        <linearGradient id={accentId} x1="120" y1="400" x2="420" y2="140" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#4f7cff" />
          <stop offset="100%" stopColor="#22d3ee" />
        </linearGradient>

        <mask id={maskId}>
          <rect width="512" height="512" fill="#FFFFFF" />
          <circle cx="108" cy="366" r="30" fill="#000000" />
          <circle cx="208.1" cy="210.4" r="30" fill="#000000" />
          <circle cx="404" cy="142" r="30" fill="#000000" />
        </mask>
      </defs>

      <rect width="512" height="512" rx="116" fill="#070B18" />
      <rect x="1.5" y="1.5" width="509" height="509" rx="114.5" stroke="#4f7cff" strokeOpacity="0.22" strokeWidth="3" />

      <path
        d="M 144 386 C 184 270, 272 206, 408 182 C 312 258, 232 322, 144 386 Z"
        fill={`url(#${accentId})`}
      />

      <path
        d="M 108 366 C 148 222, 252 158, 404 142"
        stroke="#FFFFFF"
        strokeWidth="18"
        strokeLinecap="round"
        mask={`url(#${maskId})`}
      />

      <circle cx="108" cy="366" r="18" fill="#FFFFFF" />
      <circle cx="208.1" cy="210.4" r="18" fill="#FFFFFF" />
      <circle cx="404" cy="142" r="18" fill="#FFFFFF" />
    </svg>
  );
}
