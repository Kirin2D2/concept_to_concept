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

import { FormControl, InputLabel, Select, MenuItem } from "@mui/material";
import CompareArrowsIcon from '@mui/icons-material/CompareArrows';
import SwapHorizIcon from '@mui/icons-material/SwapHoriz';

import { BarChart } from '@mui/x-charts/BarChart';

const ConceptComparison = () => {
    const [coOccurrencePairs] = useModelState("co_occurrence_pairs");
    const [associatedConceptsData] = useModelState("associated_concepts_data");
    
    const [concept1, setConcept1] = useState('');
    const [concept2, setConcept2] = useState('');
    const [comparisonData, setComparisonData] = useState(null);
    const [availableConcepts, setAvailableConcepts] = useState([]);

    // Extract available concepts from data
    useEffect(() => {
        console.log("=== DEBUG: ConceptComparison Data ===");
        console.log("coOccurrencePairs:", coOccurrencePairs);
        console.log("Length:", coOccurrencePairs?.length);
        
        if (coOccurrencePairs && coOccurrencePairs.length > 0) {
            const concepts = new Set();
            coOccurrencePairs.forEach(pair => {
                if (pair.label1) concepts.add(pair.label1);
                if (pair.label2) concepts.add(pair.label2);
            });
            const conceptList = Array.from(concepts).sort();
            console.log("Extracted concepts:", conceptList);
            setAvailableConcepts(conceptList);
        } else {
            console.log("No co-occurrence data available");
            // Fallback: try to get concepts from other sources
            if (associatedConceptsData && Object.keys(associatedConceptsData).length > 0) {
                console.log("Using associatedConceptsData as fallback");
                const concepts = Object.keys(associatedConceptsData).sort();
                setAvailableConcepts(concepts);
            }
        }
    }, [coOccurrencePairs, associatedConceptsData]);

    // Compare concepts when both are selected
    useEffect(() => {
        if (concept1 && concept2 && coOccurrencePairs && coOccurrencePairs.length > 0) {
            console.log("Performing comparison between:", concept1, "and", concept2);
            performComparison();
        } else {
            console.log("Cannot perform comparison:", { concept1, concept2, pairsLength: coOccurrencePairs?.length });
        }
    }, [concept1, concept2, coOccurrencePairs]);

    const performComparison = () => {
        // Get co-occurrence data for each concept
        const concept1Pairs = coOccurrencePairs.filter(pair => 
            pair.label1 === concept1 || pair.label2 === concept1
        );
        const concept2Pairs = coOccurrencePairs.filter(pair => 
            pair.label1 === concept2 || pair.label2 === concept2
        );

        // Calculate metrics
        const concept1TotalFreq = concept1Pairs.reduce((sum, pair) => sum + (pair.count || 0), 0);
        const concept2TotalFreq = concept2Pairs.reduce((sum, pair) => sum + (pair.count || 0), 0);
        
        // REMOVED: Average confidence calculations
        // const concept1AvgConf = concept1Pairs.reduce((sum, pair) => sum + (pair.confidence || 0), 0) / concept1Pairs.length;
        // const concept2AvgConf = concept2Pairs.reduce((sum, pair) => sum + (pair.confidence || 0), 0) / concept2Pairs.length;

        // Find shared associations
        const concept1Associates = new Set();
        const concept2Associates = new Set();
        
        concept1Pairs.forEach(pair => {
            const associate = pair.label1 === concept1 ? pair.label2 : pair.label1;
            concept1Associates.add(associate);
        });
        
        concept2Pairs.forEach(pair => {
            const associate = pair.label1 === concept2 ? pair.label2 : pair.label1;
            concept2Associates.add(associate);
        });

        const sharedAssociates = Array.from(concept1Associates).filter(a => concept2Associates.has(a));
        const uniqueToConcept1 = Array.from(concept1Associates).filter(a => !concept2Associates.has(a));
        const uniqueToConcept2 = Array.from(concept2Associates).filter(a => !concept1Associates.has(a));

        setComparisonData({
            concept1: {
                name: concept1,
                totalFrequency: concept1TotalFreq,
                // REMOVED: avgConfidence: concept1AvgConf || 0,
                associateCount: concept1Associates.size,
                uniqueAssociates: uniqueToConcept1.slice(0, 5)
            },
            concept2: {
                name: concept2,
                totalFrequency: concept2TotalFreq,
                // REMOVED: avgConfidence: concept2AvgConf || 0,
                associateCount: concept2Associates.size,
                uniqueAssociates: uniqueToConcept2.slice(0, 5)
            },
            sharedAssociates: sharedAssociates.slice(0, 5),
            // REMOVED: confidence parameters from insights
            insights: generateInsights(concept1TotalFreq, concept2TotalFreq, sharedAssociates.length)
        });
    };

    // UPDATED: Removed confidence parameters
    const generateInsights = (freq1, freq2, sharedCount) => {
        const insights = [];
        
        if (Math.abs(freq1 - freq2) > 50) {
            const dominant = freq1 > freq2 ? concept1 : concept2;
            insights.push({
                type: 'frequency',
                message: `"${dominant}" appears significantly more frequently in co-occurrence patterns`,
                severity: 'info'
            });
        }

        // REMOVED: Confidence-based insights
        // if (Math.abs(conf1 - conf2) > 0.1) {
        //     const moreConfident = conf1 > conf2 ? concept1 : concept2;
        //     insights.push({
        //         type: 'confidence',
        //         message: `"${moreConfident}" shows higher average confidence in associations`,
        //         severity: 'info'
        //     });
        // }

        if (sharedCount > 3) {
            insights.push({
                type: 'similarity',
                message: `Strong conceptual overlap detected (${sharedCount} shared associations)`,
                severity: 'success'
            });
        } else if (sharedCount === 0) {
            insights.push({
                type: 'difference',
                message: `No shared associations found - these concepts operate in different domains`,
                severity: 'warning'
            });
        }

        return insights;
    };

    const swapConcepts = () => {
        setConcept1(concept2);
        setConcept2(concept1);
    };

    // UPDATED: Removed Avg Confidence from chart data
    const chartData = comparisonData ? [
        {
            metric: 'Total Frequency',
            [concept1]: comparisonData.concept1.totalFrequency,
            [concept2]: comparisonData.concept2.totalFrequency
        },
        // REMOVED: Avg Confidence row
        // {
        //     metric: 'Avg Confidence',
        //     [concept1]: (comparisonData.concept1.avgConfidence * 100).toFixed(1),
        //     [concept2]: (comparisonData.concept2.avgConfidence * 100).toFixed(1)
        // },
        {
            metric: 'Associate Count',
            [concept1]: comparisonData.concept1.associateCount,
            [concept2]: comparisonData.concept2.associateCount
        }
    ] : [];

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
                    <CompareArrowsIcon /> Concept Comparison
                </Typography>
                
                <Typography variant="body2" sx={{ color: '#6c757d', marginBottom: '20px' }}>
                    Compare how two different concepts behave across your dataset. Perfect for investigating potential biases or differences.
                </Typography>

                {/* Concept Selection */}
                <Box sx={{ display: 'flex', gap: '15px', alignItems: 'center', marginBottom: '20px' }}>
                    <FormControl size="small" sx={{ minWidth: 150, flex: 1 }}>
                        <InputLabel>First Concept</InputLabel>
                        <Select
                            value={concept1}
                            label="First Concept"
                            onChange={(e) => setConcept1(e.target.value)}
                            disabled={availableConcepts.length === 0}
                        >
                            {availableConcepts.length > 0 ? (
                                availableConcepts.map((concept) => (
                                    <MenuItem key={concept} value={concept}>{concept}</MenuItem>
                                ))
                            ) : (
                                <MenuItem disabled>No concepts available</MenuItem>
                            )}
                        </Select>
                    </FormControl>

                    <Button
                        variant="outlined"
                        size="small"
                        onClick={swapConcepts}
                        disabled={!concept1 || !concept2}
                        sx={{ 
                            minWidth: '40px',
                            borderColor: '#06b2af',
                            color: '#06b2af',
                            '&:hover': {
                                borderColor: '#06b2af',
                                backgroundColor: 'rgba(6, 178, 175, 0.1)'
                            }
                        }}
                    >
                        <SwapHorizIcon />
                    </Button>

                    <FormControl size="small" sx={{ minWidth: 150, flex: 1 }}>
                        <InputLabel>Second Concept</InputLabel>
                        <Select
                            value={concept2}
                            label="Second Concept"
                            onChange={(e) => setConcept2(e.target.value)}
                            disabled={availableConcepts.length === 0}
                        >
                            {availableConcepts.length > 0 ? (
                                availableConcepts.map((concept) => (
                                    <MenuItem key={concept} value={concept}>{concept}</MenuItem>
                                ))
                            ) : (
                                <MenuItem disabled>No concepts available</MenuItem>
                            )}
                        </Select>
                    </FormControl>
                </Box>

                {/* Comparison Results */}
                {comparisonData ? (
                    <Box>
                        {/* Insights */}
                        {comparisonData.insights.map((insight, index) => (
                            <Alert 
                                key={index} 
                                severity={insight.severity} 
                                sx={{ marginBottom: '10px', fontSize: '0.875rem' }}
                            >
                                {insight.message}
                            </Alert>
                        ))}

                        {/* Comparison Chart */}
                        <Box sx={{ height: '300px', marginBottom: '20px' }}>
                            <BarChart
                                dataset={chartData}
                                xAxis={[{ scaleType: 'band', dataKey: 'metric' }]}
                                series={[
                                    { dataKey: concept1, label: concept1, color: '#06b2af' },
                                    { dataKey: concept2, label: concept2, color: 'rgba(6, 178, 175, 0.6)' }
                                ]}
                                height={300}
                                margin={{ top: 20, bottom: 50, left: 40, right: 40 }}
                            />
                        </Box>

                        {/* Shared Associations */}
                        {comparisonData.sharedAssociates.length > 0 && (
                            <Box sx={{ marginBottom: '15px' }}>
                                <Typography variant="subtitle2" sx={{ marginBottom: '10px', fontWeight: '600' }}>
                                    Shared Associations:
                                </Typography>
                                <Box sx={{ display: 'flex', gap: '8px', flexWrap: 'wrap' }}>
                                    {comparisonData.sharedAssociates.map((associate, index) => (
                                        <Chip 
                                            key={index} 
                                            label={associate} 
                                            size="small" 
                                            sx={{ backgroundColor: 'rgba(6, 178, 175, 0.1)', color: '#06b2af' }}
                                        />
                                    ))}
                                </Box>
                            </Box>
                        )}

                        {/* Unique Associations */}
                        <Grid container spacing={2}>
                            <Grid xs={6}>
                                <Typography variant="subtitle2" sx={{ marginBottom: '10px', fontWeight: '600' }}>
                                    Unique to "{concept1}":
                                </Typography>
                                <Box sx={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                                    {comparisonData.concept1.uniqueAssociates.map((associate, index) => (
                                        <Chip 
                                            key={index} 
                                            label={associate} 
                                            size="small" 
                                            variant="outlined"
                                            sx={{ borderColor: '#06b2af', color: '#06b2af' }}
                                        />
                                    ))}
                                </Box>
                            </Grid>
                            <Grid xs={6}>
                                <Typography variant="subtitle2" sx={{ marginBottom: '10px', fontWeight: '600' }}>
                                    Unique to "{concept2}":
                                </Typography>
                                <Box sx={{ display: 'flex', gap: '4px', flexWrap: 'wrap' }}>
                                    {comparisonData.concept2.uniqueAssociates.map((associate, index) => (
                                        <Chip 
                                            key={index} 
                                            label={associate} 
                                            size="small" 
                                            variant="outlined"
                                            sx={{ borderColor: 'rgba(6, 178, 175, 0.6)', color: 'rgba(6, 178, 175, 0.8)' }}
                                        />
                                    ))}
                                </Box>
                            </Grid>
                        </Grid>
                    </Box>
                ) : (
                    <Box sx={{ 
                        height: '250px', 
                        display: 'flex', 
                        alignItems: 'center', 
                        justifyContent: 'center',
                        border: '2px dashed #06b2af',
                        borderRadius: '8px',
                        color: '#6c757d'
                    }}>
                        <Typography variant="body2">
                            Select two concepts to see comparison
                        </Typography>
                    </Box>
                )}
            </CardContent>
        </Card>
    );
};

export default ConceptComparison;