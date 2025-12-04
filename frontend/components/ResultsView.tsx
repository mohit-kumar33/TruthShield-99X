"use client";

import { motion } from "framer-motion";
import { ShieldCheck, ShieldAlert, Activity, Eye, Fingerprint, Zap } from "lucide-react";

interface ResultsViewProps {
    result: any;
}

export default function ResultsView({ result }: ResultsViewProps) {
    if (!result) return null;

    const isFake = result.verdict === "FAKE";
    const probability = (result.probability * 100).toFixed(2);
    const color = isFake ? "text-red-500" : "text-green-500";
    const bgColor = isFake ? "bg-red-500/10" : "bg-green-500/10";
    const borderColor = isFake ? "border-red-500/20" : "border-green-500/20";

    return (
        <div className="w-full max-w-4xl mx-auto p-6 space-y-8">
            {/* Main Verdict Card */}
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className={`p-8 rounded-2xl border ${borderColor} ${bgColor} text-center relative overflow-hidden`}
            >
                <div className="relative z-10">
                    <div className="flex justify-center mb-4">
                        {isFake ? <ShieldAlert size={64} className="text-red-500" /> : <ShieldCheck size={64} className="text-green-500" />}
                    </div>
                    <h2 className="text-4xl font-bold mb-2">{result.verdict}</h2>
                    <p className="text-xl text-gray-300">Confidence Score</p>
                    <div className={`text-6xl font-black mt-2 ${color}`}>
                        {probability}%
                    </div>
                </div>
            </motion.div>

            {/* Evidence Grid */}
            <div className="grid grid-cols-1 gap-6">
                <CategorySection
                    title="Visual Artifacts"
                    icon={<Eye />}
                    models={[
                        { name: "XceptionNet++", key: "xception", desc: "Face warping artifacts" },
                        { name: "EfficientNet-B7 SR", key: "efficient", desc: "Super-resolution inconsistencies" },
                        { name: "ViT-L/14", key: "vit", desc: "Global structural consistency" },
                        { name: "Swin Transformer V2", key: "swin", desc: "Hierarchical local features" }
                    ]}
                    evidence={result.evidence}
                />
                <CategorySection
                    title="Physiological Signals"
                    icon={<Activity />}
                    models={[
                        { name: "Super-rPPG", key: "rppg", desc: "Heartbeat pulse detection" },
                        { name: "Thermal Gradient", key: "thermal", desc: "Blood flow heat patterns" },
                        { name: "Eye Reflection", key: "eye", desc: "Corneal reflection physics" },
                        { name: "3DMM++ Geometry", key: "3dmm", desc: "Facial depth consistency" }
                    ]}
                    evidence={result.evidence}
                />
                <CategorySection
                    title="GAN Fingerprints"
                    icon={<Fingerprint />}
                    models={[
                        { name: "NFC Classifier", key: "nfc", desc: "GAN fingerprint detection" },
                        { name: "DFFD Detector", key: "dffd", desc: "Diffusion model artifacts" },
                        { name: "NRGD Detector", key: "nrgd", desc: "Noise residue analysis" }
                    ]}
                    evidence={result.evidence}
                />
                <CategorySection
                    title="Temporal Consistency"
                    icon={<Zap />}
                    models={[
                        { name: "Temporal Transformer", key: "temporal", desc: "Video coherence" },
                        { name: "Blink Dynamics", key: "blink", desc: "Blinking patterns" },
                        { name: "Micro-Expressions", key: "micro", desc: "Subtle facial movements" },
                        { name: "SyncNet++", key: "sync", desc: "Lip-sync consistency" },
                        { name: "Semantic AV", key: "sem_av", desc: "Audio-visual mismatch" }
                    ]}
                    evidence={result.evidence}
                />
            </div>
        </div>
    );
}

function CategorySection({ title, icon, models, evidence }: any) {
    return (
        <div className="space-y-3">
            <div className="flex items-center gap-2 text-xl font-bold text-primary">
                {icon}
                <h3>{title}</h3>
            </div>
            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {models.map((model: any) => (
                    <EvidenceCard
                        key={model.key}
                        title={model.name}
                        score={evidence?.[model.key]}
                        desc={model.desc}
                    />
                ))}
            </div>
        </div>
    );
}

function EvidenceCard({ title, score, desc }: any) {
    const percentage = score ? (score * 100).toFixed(1) : 0;
    const isHigh = score > 0.5;

    return (
        <div className="p-3 rounded-lg bg-card border border-gray-800 hover:border-primary/30 transition-colors">
            <div className="flex justify-between items-start mb-2">
                <div>
                    <h4 className="font-semibold text-sm">{title}</h4>
                    <p className="text-[10px] text-gray-400">{desc}</p>
                </div>
                <span className={`font-mono font-bold text-sm ${isHigh ? "text-red-400" : "text-green-400"}`}>
                    {percentage}%
                </span>
            </div>
            <div className="h-1 bg-gray-800 rounded-full overflow-hidden">
                <div
                    className={`h-full ${isHigh ? "bg-red-500" : "bg-green-500"}`}
                    style={{ width: `${percentage}%` }}
                />
            </div>
        </div>
    );
}
