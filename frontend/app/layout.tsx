import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
    title: "TruthShield-99X",
    description: "Advanced Deepfake Detection System",
};

export default function RootLayout({
    children,
}: Readonly<{
    children: React.ReactNode;
}>) {
    return (
        <html lang="en">
            <body className="antialiased min-h-screen bg-dark text-white selection:bg-primary selection:text-black">
                {children}
            </body>
        </html>
    );
}
