import type { Metadata, Viewport } from "next";
import { Fraunces, Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const fraunces = Fraunces({
  subsets: ["latin"],
  variable: "--font-fraunces",
  display: "swap",
  axes: ["opsz"],
});

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  display: "swap",
});

export const metadata: Metadata = {
  title: "PY-DAMON — Real-time exam integrity, watched by AI, decided by humans",
  description:
    "PY-DAMON is a real-time computer-vision anti-cheating monitor for exam halls. It detects phones and laptops near students, scores suspicion over time, and flags incidents to a human proctor — it never auto-accuses.",
  metadataBase: new URL("https://pydamon.example"),
  openGraph: {
    title: "PY-DAMON — Real-time exam integrity, decided by humans",
    description:
      "Computer-vision support for exam invigilators. Detects device use, scores suspicion, flags to a proctor. Runs locally. Windows, Python 3.11+.",
    type: "website",
  },
};

export const viewport: Viewport = {
  themeColor: "#0f0f0f",
  colorScheme: "dark",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${fraunces.variable} ${inter.variable} ${jetbrainsMono.variable}`}
    >
      <body className="bg-ink text-chalk antialiased">{children}</body>
    </html>
  );
}
