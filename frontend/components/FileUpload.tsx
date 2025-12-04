"use client";

import { useState, useRef } from "react";
import axios from "axios";
import { Upload, FileVideo, CheckCircle, AlertCircle } from "lucide-react";
import { motion } from "framer-motion";

interface FileUploadProps {
    onUploadComplete: (taskId: string) => void;
}

export default function FileUpload({ onUploadComplete }: FileUploadProps) {
    const [dragActive, setDragActive] = useState(false);
    const [file, setFile] = useState<File | null>(null);
    const [uploading, setUploading] = useState(false);
    const [progress, setProgress] = useState(0);
    const inputRef = useRef<HTMLInputElement>(null);

    const handleDrag = (e: React.DragEvent) => {
        e.preventDefault();
        e.stopPropagation();
        if (e.type === "dragenter" || e.type === "dragover") {
            setDragActive(true);
        } else if (e.type === "dragleave") {
            setDragActive(false);
        }
    };

    const handleDrop = (e: React.DragEvent) => {
        e.preventDefault();
        e.stopPropagation();
        setDragActive(false);
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            setFile(e.dataTransfer.files[0]);
        }
    };

    const handleChange = (e: React.ChangeEvent<HTMLInputElement>) => {
        e.preventDefault();
        if (e.target.files && e.target.files[0]) {
            setFile(e.target.files[0]);
        }
    };

    const uploadFile = async () => {
        if (!file) return;
        setUploading(true);

        const formData = new FormData();
        formData.append("file", file);

        try {
            const res = await axios.post("http://localhost:8000/api/upload", formData, {
                onUploadProgress: (progressEvent) => {
                    const percentCompleted = Math.round((progressEvent.loaded * 100) / (progressEvent.total || 1));
                    setProgress(percentCompleted);
                }
            });

            if (res.data.task_id) {
                onUploadComplete(res.data.task_id);
            }
        } catch (err) {
            console.error("Upload failed", err);
            setUploading(false);
        }
    };

    return (
        <div className="w-full max-w-xl mx-auto p-6">
            <div
                className={`relative border-2 border-dashed rounded-xl p-10 text-center transition-all duration-300 ${dragActive ? "border-primary bg-primary/10" : "border-gray-600 hover:border-gray-400"
                    }`}
                onDragEnter={handleDrag}
                onDragLeave={handleDrag}
                onDragOver={handleDrag}
                onDrop={handleDrop}
            >
                <input
                    ref={inputRef}
                    type="file"
                    className="hidden"
                    onChange={handleChange}
                    accept="video/*,image/*"
                />

                {!file ? (
                    <div className="flex flex-col items-center gap-4 cursor-pointer" onClick={() => inputRef.current?.click()}>
                        <div className="p-4 rounded-full bg-gray-800 text-primary">
                            <Upload size={32} />
                        </div>
                        <div>
                            <p className="text-lg font-medium">Drag & Drop or Click to Upload</p>
                            <p className="text-sm text-gray-400">Supports MP4, AVI, JPG, PNG</p>
                        </div>
                    </div>
                ) : (
                    <div className="flex flex-col items-center gap-4">
                        <FileVideo size={48} className="text-primary" />
                        <p className="text-lg font-medium">{file.name}</p>
                        <p className="text-sm text-gray-400">{(file.size / (1024 * 1024)).toFixed(2)} MB</p>

                        {!uploading ? (
                            <button
                                onClick={uploadFile}
                                className="px-6 py-2 bg-primary text-black font-bold rounded-lg hover:bg-primary/80 transition-colors"
                            >
                                Start Analysis
                            </button>
                        ) : (
                            <div className="w-full mt-4">
                                <div className="h-2 bg-gray-700 rounded-full overflow-hidden">
                                    <motion.div
                                        className="h-full bg-primary"
                                        initial={{ width: 0 }}
                                        animate={{ width: `${progress}%` }}
                                    />
                                </div>
                                <p className="text-sm text-right mt-1">{progress}% Uploaded</p>
                            </div>
                        )}
                    </div>
                )}
            </div>
        </div>
    );
}
