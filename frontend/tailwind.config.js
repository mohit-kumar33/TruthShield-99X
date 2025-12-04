/** @type {import('tailwindcss').Config} */
module.exports = {
    content: [
        "./app/**/*.{js,ts,jsx,tsx,mdx}",
        "./pages/**/*.{js,ts,jsx,tsx,mdx}",
        "./components/**/*.{js,ts,jsx,tsx,mdx}",
    ],
    theme: {
        extend: {
            colors: {
                background: "var(--background)",
                foreground: "var(--foreground)",
                primary: "#00f2ea", // Cyberpunk Cyan
                secondary: "#ff0055", // Cyberpunk Pink
                dark: "#0a0a0a",
                card: "#1a1a1a"
            },
        },
    },
    plugins: [],
};
