import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      fontFamily: {
        sans:    ["Inter", "system-ui", "sans-serif"],
        display: ["'Space Grotesk'", "sans-serif"],
        mono:    ["'JetBrains Mono'", "monospace"],
      },
      colors: {
        // Design tokens
        base:    "#070b14",
        raised:  "#0d1220",
        overlay: "#111827",
        subtle:  "#1a2235",

        violet: {
          DEFAULT: "#7c3aed",
          light:   "#9f67ff",
          dim:     "rgba(124,58,237,0.25)",
        },
        cyan: {
          DEFAULT: "#06b6d4",
          dim:     "rgba(6,182,212,0.2)",
        },

        "text-primary":   "#f0f4ff",
        "text-secondary": "#8b9ab8",
        "text-muted":     "#4d5d78",
        "text-code":      "#a5b4fc",

        border: "rgba(255,255,255,0.07)",
        glass:  "rgba(255,255,255,0.03)",
      },
      backgroundImage: {
        "gradient-violet": "linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%)",
        "gradient-brand":  "linear-gradient(135deg, #9f67ff 0%, #06b6d4 100%)",
        "gradient-dark":   "linear-gradient(180deg, #0d1220 0%, #070b14 100%)",
      },
      boxShadow: {
        "glow-violet": "0 0 20px rgba(124,58,237,0.3), 0 0 60px rgba(124,58,237,0.1)",
        "glow-violet-sm": "0 0 12px rgba(124,58,237,0.3)",
        "glow-cyan":   "0 0 20px rgba(6,182,212,0.2)",
        "glass":       "0 4px 32px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.05)",
      },
      borderRadius: {
        "xl2": "20px",
        "xl3": "28px",
      },
      animation: {
        "fade-up":   "fadeUp 0.4s cubic-bezier(0.16,1,0.3,1) forwards",
        "fade-in":   "fadeIn 0.3s ease forwards",
        "pulse-dot": "pulseDot 1.4s ease-in-out infinite",
        "shimmer":   "shimmer 1.8s ease-in-out infinite",
        "drift":     "drift1 20s ease-in-out infinite alternate",
      },
      keyframes: {
        fadeUp: {
          "0%":   { opacity: "0", transform: "translateY(16px)" },
          "100%": { opacity: "1", transform: "translateY(0)" },
        },
        fadeIn: {
          "0%":   { opacity: "0" },
          "100%": { opacity: "1" },
        },
        pulseDot: {
          "0%, 100%": { opacity: "0.2", transform: "scale(0.7)" },
          "50%":      { opacity: "1",   transform: "scale(1)" },
        },
        shimmer: {
          "0%":   { backgroundPosition: "-200% 0" },
          "100%": { backgroundPosition:  "200% 0" },
        },
        drift1: {
          "from": { transform: "translate(0,0) scale(1)" },
          "to":   { transform: "translate(60px,40px) scale(1.1)" },
        },
      },
    },
  },
  plugins: [],
};

export default config;
