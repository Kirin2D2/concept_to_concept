import React, { useState, useEffect } from 'react';
import { useModelState } from "@anywidget/react";

import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Grid from '@mui/material/Grid2';
import Typography from '@mui/material/Typography';
import Box from '@mui/material/Box';
import Button from '@mui/material/Button';
import Chip from '@mui/material/Chip';
import Alert from '@mui/material/Alert';

import AnalyticsIcon from '@mui/icons-material/Analytics';

const DetailedAnalytics = () => {
    const [coOccurrencePairs] = useModelState("co_occurrence_pairs");
    const [conceptPersistenceData] = useModelState("concept_persistence_data");
    
    const [analytics, setAnalytics] = useState(null);

    useEffect(() => {
        if (coOccurrencePairs && conceptPersistenceData) {
            calculateAnalytics();
        }
    }, [coOccurrencePairs, conceptPersistenceData]);

    const calculateAnalytics = () => {
        // Dataset overview
        const totalPairs = coOccurrencePairs.length;
        const totalConcepts = new Set([
            ...coOccurrencePairs.flatMap(pair => [pair.label1, pair.label2])
        ]).size;

        // Frequency analysis
        const frequencies = coOccurrencePairs.map(pair => pair.count || 0);
        const avgFrequency = frequencies.reduce((a, b) => a + b, 0) / frequencies.length;
        const maxFrequency = Math.max(...frequencies);
        const minFrequency = Math.min(...frequencies);

        // REMOVED: Confidence analysis
        // const confidences = coOccurrencePairs.map(pair => pair.confidence || 0);
        // const avgConfidence = confidences.reduce((a, b) => a + b, 0) / confidences.length;
        // const highConfidencePairs = coOccurrencePairs.filter(pair => (pair.confidence || 0) > 0.8).length;

        // Top concepts by frequency
        const conceptFrequencies = {};
        coOccurrencePairs.forEach(pair => {
            conceptFrequencies[pair.label1] = (conceptFrequencies[pair.label1] || 0) + (pair.count || 0);
            conceptFrequencies[pair.label2] = (conceptFrequencies[pair.label2] || 0) + (pair.count || 0);
        });

        const topConcepts = Object.entries(conceptFrequencies)
            .sort(([,a], [,b]) => b - a)
            .slice(0, 10)
            .map(([concept, freq]) => ({ concept, frequency: freq }));

        // Bias indicators
        const genderTerms = ['man', 'woman', 'male', 'female', 'boy', 'girl'];
        const professionTerms = ['doctor', 'nurse', 'teacher', 'engineer', 'lawyer', 'chef'];
        
        const genderProfessionPairs = coOccurrencePairs.filter(pair => {
            const hasGender = genderTerms.some(term => 
                pair.label1.toLowerCase().includes(term) || pair.label2.toLowerCase().includes(term)
            );
            const hasProfession = professionTerms.some(term => 
                pair.label1.toLowerCase().includes(term) || pair.label2.toLowerCase().includes(term)
            );
            return hasGender && hasProfession;
        });

        setAnalytics({
            overview: {
                totalPairs,
                totalConcepts,
                avgFrequency: avgFrequency.toFixed(1),
                maxFrequency,
                minFrequency
            },
            // REMOVED: quality section
            // quality: {
            //     avgConfidence: (avgConfidence * 100).toFixed(1),
            //     highConfidencePairs,
            //     qualityScore: ((avgConfidence * 0.7 + (highConfidencePairs / totalPairs) * 0.3) * 100).toFixed(1)
            // },
            topConcepts,
            biasIndicators: {
                genderProfessionPairs: genderProfessionPairs.length,
                potentialBias: genderProfessionPairs.length > 10
            }
        });
    };

    const exportData = () => {
        const dataToExport = {
            timestamp: new Date().toISOString(),
            analytics,
            rawData: {
                coOccurrencePairs: coOccurrencePairs.slice(0, 100), // Limit for export
                conceptPersistence: conceptPersistenceData.slice(0, 50)
            }
        };
        
        const blob = new Blob([JSON.stringify(dataToExport, null, 2)], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `concept-analysis-${new Date().toISOString().split('T')[0]}.json`;
        a.click();
    };

    return (
        <Card sx={{ 
            padding: '25px', 
            borderRadius: '15px', 
            boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
            borderTop: '4px solid #06b2af',
            height: '100%'
        }}>
            <CardContent>
                <Typography variant="h6" sx={{ 
                    marginBottom: '20px', 
                    color: '#06b2af',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px'
                }}>
                    <AnalyticsIcon /> Detailed Analytics
                </Typography>
                
                <Typography variant="body2" sx={{ color: '#6c757d', marginBottom: '20px' }}>
                    View comprehensive statistics and export data for further analysis. Perfect for detailed reports and presentations.
                </Typography>

                {analytics ? (
                    <Box>
                        {/* Overview Statistics */}
                        <Box sx={{ 
                            background: 'linear-gradient(135deg, rgba(6, 178, 175, 0.05), rgba(6, 178, 175, 0.1))',
                            padding: '20px',
                            borderRadius: '12px',
                            marginBottom: '20px'
                        }}>
                            <Typography variant="subtitle1" sx={{ marginBottom: '15px', fontWeight: '600' }}>
                                Dataset Overview
                            </Typography>
                            <Grid container spacing={3}>
                                <Grid xs={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h5" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                            {analytics.overview.totalPairs.toLocaleString()}
                                        </Typography>
                                        <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                            Total Pairs
                                        </Typography>
                                    </Box>
                                </Grid>
                                <Grid xs={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h5" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                            {analytics.overview.totalConcepts}
                                        </Typography>
                                        <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                            Unique Concepts
                                        </Typography>
                                    </Box>
                                </Grid>
                                <Grid xs={4}>
                                    <Box sx={{ textAlign: 'center' }}>
                                        <Typography variant="h5" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                            {analytics.overview.avgFrequency}
                                        </Typography>
                                        <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                            Avg Frequency
                                        </Typography>
                                    </Box>
                                </Grid>
                            </Grid>
                        </Box>

                        {/* REMOVED: Quality Metrics section completely
                        <Box sx={{ 
                            background: 'white',
                            border: '1px solid rgba(6, 178, 175, 0.2)',
                            padding: '15px',
                            borderRadius: '8px',
                            marginBottom: '20px'
                        }}>
                            <Typography variant="subtitle2" sx={{ marginBottom: '10px', fontWeight: '600' }}>
                                Data Quality Score: {analytics.quality.qualityScore}%
                            </Typography>
                            <Typography variant="body2" sx={{ color: '#6c757d', fontSize: '0.875rem' }}>
                                Average Confidence: {analytics.quality.avgConfidence}% • 
                                High Confidence Pairs: {analytics.quality.highConfidencePairs}
                            </Typography>
                        </Box>
                        */}

                        {/* Top Concepts */}
                        <Box sx={{ marginBottom: '20px' }}>
                            <Typography variant="subtitle2" sx={{ marginBottom: '10px', fontWeight: '600' }}>
                                Most Frequent Concepts
                            </Typography>
                            <Box sx={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                                {analytics.topConcepts.slice(0, 8).map((item, index) => (
                                    <Chip 
                                        key={index}
                                        label={`${item.concept} (${item.frequency})`}
                                        size="small"
                                        sx={{ 
                                            backgroundColor: index < 3 ? '#06b2af' : 'rgba(6, 178, 175, 0.1)',
                                            color: index < 3 ? 'white' : '#06b2af'
                                        }}
                                    />
                                ))}
                            </Box>
                        </Box>

                        {/* Bias Detection */}
                        {analytics.biasIndicators.potentialBias && (
                            <Alert severity="warning" sx={{ marginBottom: '20px' }}>
                                <Typography variant="subtitle2">Potential Bias Detected</Typography>
                                <Typography variant="body2">
                                    Found {analytics.biasIndicators.genderProfessionPairs} gender-profession associations. 
                                    Consider investigating these patterns for potential bias.
                                </Typography>
                            </Alert>
                        )}

                        {/* Export Button */}
                        <Box sx={{ textAlign: 'center' }}>
                            <Button
                                variant="contained"
                                onClick={exportData}
                                sx={{
                                    backgroundColor: '#06b2af',
                                    '&:hover': {
                                        backgroundColor: 'rgba(6, 178, 175, 0.9)'
                                    }
                                }}
                            >
                                Export Analysis Report
                            </Button>
                        </Box>
                    </Box>
                ) : (
                    <Box sx={{ 
                        height: '350px', 
                        display: 'flex', 
                        alignItems: 'center', 
                        justifyContent: 'center',
                        border: '2px dashed #06b2af',
                        borderRadius: '8px',
                        color: '#6c757d'
                    }}>
                        <Typography variant="body2">
                            Loading analytics...
                        </Typography>
                    </Box>
                )}
            </CardContent>
        </Card>
    );
};

export default DetailedAnalytics;