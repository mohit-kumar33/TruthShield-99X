"use client";

import { useState, useEffect } from "react";
import axios from "axios";
import FileUpload from "../components/FileUpload";
import ResultsView from "../components/ResultsView";
import { Loader2, ShieldAlert } from "lucide-react";

export default function Home() {
    const [taskId, setTaskId] = useState<string | null>(null);
    const [status, setStatus] = useState<string>("idle"); // idle, processing, completed
    const [result, setResult] = useState<any>(null);

    useEffect(() => {
        let interval: NodeJS.Timeout;

        if (taskId && status === "processing") {
            interval = setInterval(async () => {
                try {
                    const res = await axios.get(`http://localhost:8000/api/result/${taskId}`);
                    const data = res.data;

                    if (data.status === "completed") {
                        setResult(data);
                        setStatus("completed");
                        clearInterval(interval);
                    } else if (data.status === "failed") {
                        setStatus("failed");
                        clearInterval(interval);
                    }
                } catch (err) {
                    console.error("Polling error", err);
                }
            }, 2000);
        }

        return () => clearInterval(interval);
    }, [taskId, status]);

    const handleUploadComplete = (id: string) => {
        setTaskId(id);
        setStatus("processing");
    };

    return (
        <main className="min-h-screen flex flex-col items-center p-8 bg-[url('/grid.svg')] bg-fixed">
            <div className="w-full max-w-6xl z-10">
                <header className="flex justify-between items-center mb-12">
                    <div>
                        <h1 className="text-5xl font-black tracking-tighter bg-clip-text text-transparent bg-gradient-to-r from-primary to-secondary">
                            TRUTHSHIELD-99X
                        </h1>
                        <p className="text-gray-400 mt-2 text-lg">
                            Enhanced 2.0 Deepfake Detection System
                        </p>
                    </div>
                    <div className="flex gap-4">
                        <div className="px-4 py-1 rounded-full border border-primary/30 bg-primary/5 text-primary text-sm font-mono">
                            SYSTEM ONLINE
                        </div>
                        <div className="px-4 py-1 rounded-full border border-gray-700 bg-gray-900 text-gray-400 text-sm font-mono">
                            v2.0.0
                        </div>
                    </div>
                </header>

                {status === "idle" && (
                    <div className="glass-panel rounded-2xl p-12 animate-in fade-in slide-in-from-bottom-4 duration-700">
                        <div className="text-center mb-8">
                            <h2 className="text-2xl font-bold mb-2">Initialize Analysis</h2>
                            <p className="text-gray-400">Upload media to begin the 16-model forensic scan.</p>
                        </div>
                        <FileUpload onUploadComplete={handleUploadComplete} />
                    </div>
                )}

                {status === "processing" && (
                    <div className="flex flex-col items-center justify-center py-20">
                        <Loader2 size={64} className="text-primary animate-spin mb-6" />
                        <h2 className="text-2xl font-bold animate-pulse">Analyzing Media...</h2>
                        <p className="text-gray-400 mt-2">Running Triple Fusion Engine 2.0</p>
                        <div className="mt-8 grid grid-cols-4 gap-2 w-full max-w-md">
                            {[...Array(4)].map((_, i) => (
                                <div key={i} className="h-1 bg-gray-800 rounded-full overflow-hidden">
                                    <div className="h-full bg-primary animate-progress" style={{ animationDelay: `${i * 0.2}s` }} />
                                </div>
                            ))}
                        </div>
                    </div>
                )}

                {status === "failed" && (
                    <div className="glass-panel rounded-2xl p-12 text-center animate-in fade-in slide-in-from-bottom-4">
                        <div className="flex justify-center mb-4">
                            <div className="p-4 rounded-full bg-red-500/20 text-red-500">
                                <ShieldAlert size={48} />
                            </div>
                        </div>
                        <h2 className="text-2xl font-bold mb-2 text-red-500">Analysis Failed</h2>
                        <p className="text-gray-400 mb-6">
                            {result?.error || "An unexpected error occurred during processing."}
                        </p>
                        <button
                            onClick={() => {
                                setStatus("idle");
                                setTaskId(null);
                                setResult(null);
                            }}
                            className="px-6 py-2 bg-gray-800 hover:bg-gray-700 rounded-lg transition-colors"
                        >
                            Try Again
                        </button>
                    </div>
                )}

                {status === "completed" && (
                    <div className="animate-in zoom-in duration-500">
                        <ResultsView result={result} />
                        <div className="text-center mt-8">
                            <button
                                onClick={() => {
                                    setStatus("idle");
                                    setTaskId(null);
                                    setResult(null);
                                }}
                                className="text-gray-400 hover:text-white underline"
                            >
                                Analyze Another File
                            </button>
                        </div>
                    </div>
                )}
            </div>
        </main>
    );
}
