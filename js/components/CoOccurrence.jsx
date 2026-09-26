import React, { useState } from "react";
import { useModelState } from '@anywidget/react';
import { DataGrid } from '@mui/x-data-grid';

import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Collapse from '@mui/material/Collapse';
import Grid from '@mui/material/Grid2';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import Chip from '@mui/material/Chip';
import Box from '@mui/material/Box';

import { MenuItem, InputLabel, FormControl, Select } from "@mui/material";
import { styled } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import SearchIcon from '@mui/icons-material/Search';
import { IconButton } from "@mui/material";

const ExpandMore = styled((props) => {
  const { expand, ...other } = props;
  return <IconButton {...other} />;
})(({ theme }) => ({
  marginLeft: '0px',
  transition: theme.transitions.create('transform', {
    duration: theme.transitions.duration.shortest,
  }),
  variants: [
    {
      props: ({ expand }) => !expand,
      style: {
        transform: 'rotate(0deg)',
      },
    },
    {
      props: ({ expand }) => !!expand,
      style: {
        transform: 'rotate(180deg)',
      },
    },
  ],
}));

const ClickableLabel = styled(Chip)(({ theme }) => ({
  cursor: 'pointer',
  transition: 'all 0.2s ease',
  fontSize: '0.875rem',
  fontWeight: '500',
  '&:hover': {
    backgroundColor: '#06b2af',
    color: 'white',
    transform: 'scale(1.02)',
  },
  '&.highlighted': {
    backgroundColor: '#06b2af',
    color: 'white',
  },
}));

const CoOccurrence = () => {
    const [coOccurrencePairs, setCoOccurrencePairs] = useModelState("co_occurrence_pairs");
    const [filterText, setFilterText] = useState("");
    const [sortBy, setSortBy] = useState("count");
    const [focusMode, setFocusMode] = useState("all");
    const [minCount, setMinCount] = useState(0);
    const [highlightedLabel, setHighlightedLabel] = useState("");

    const [expanded, setExpanded] = React.useState(true);

    const handleExpandClick = () => {
        setExpanded(!expanded);
    };

    const handleLabelClick = (label) => {
        setHighlightedLabel(highlightedLabel === label ? "" : label);
        setFilterText(label);
    };

    // Debug logging - IMPORTANT FOR TROUBLESHOOTING
    React.useEffect(() => {
        console.log("=== DEBUG: CoOccurrence Data ===");
        console.log("coOccurrencePairs:", coOccurrencePairs);
        if (coOccurrencePairs && coOccurrencePairs.length > 0) {
            console.log("First item:", coOccurrencePairs[0]);
            console.log("First item keys:", Object.keys(coOccurrencePairs[0]));
            console.log("First item values:", Object.values(coOccurrencePairs[0]));
            console.log("Count value type:", typeof coOccurrencePairs[0].count);
            console.log("Count raw value:", coOccurrencePairs[0].count);
        }
        console.log("================================");
    }, [coOccurrencePairs]);

    const filteredRows = (coOccurrencePairs || [])
        .filter((row) => {
            // Text filter
            if (filterText) {
                const textMatch = row.label1.toLowerCase().includes(filterText.toLowerCase()) ||
                                row.label2.toLowerCase().includes(filterText.toLowerCase());
                if (!textMatch) return false;
            }

            // Focus mode filter
            if (focusMode !== "all") {
                const genderTerms = ['man', 'woman', 'male', 'female', 'boy', 'girl'];
                const ageTerms = ['young', 'old', 'elderly', 'middle-aged', 'teen', 'adult'];
                const professionTerms = ['doctor', 'nurse', 'teacher', 'engineer', 'lawyer', 'chef', 'artist'];

                const terms = focusMode === 'gender' ? genderTerms :
                             focusMode === 'age' ? ageTerms :
                             focusMode === 'profession' ? professionTerms : [];
                
                const focusMatch = terms.some(term => 
                    row.label1.toLowerCase().includes(term) || 
                    row.label2.toLowerCase().includes(term)
                );
                if (!focusMatch) return false;
            }

            // Min count filter
            return (row.count || 0) >= minCount;
        })
        .sort((a, b) => {
            if (sortBy === 'count') return (b.count || 0) - (a.count || 0);
            if (sortBy === 'confidence') return (b.confidence || 0) - (a.confidence || 0);
            if (sortBy === 'support') return (b.support || 0) - (a.support || 0);
            if (sortBy === 'alphabetical') return a.label1.localeCompare(b.label1);
            return 0;
        });

    // Custom cell renderer for clickable labels
    const renderClickableCell = (params, field) => {
        const value = params.row[field];
        const isHighlighted = highlightedLabel === value;
        
        return (
            <ClickableLabel
                label={value}
                size="small"
                className={isHighlighted ? 'highlighted' : ''}
                onClick={(e) => {
                    e.stopPropagation();
                    handleLabelClick(value);
                }}
                sx={{
                    maxWidth: '140px',
                    '& .MuiChip-label': {
                        fontSize: '0.8rem',
                        fontWeight: '500',
                    }
                }}
            />
        );
    };
    const columns = [
        {
            field: 'label1',
            headerName: 'Primary Concept',
            flex: 1.2, // Slightly more space for concept columns
            minWidth: 220,
            maxWidth: 280,
            renderCell: (params) => renderClickableCell(params, 'label1'),
        },
        {
            field: 'label2',
            headerName: 'Secondary Concept',
            flex: 1.2, // Slightly more space for concept columns
            minWidth: 220,
            maxWidth: 280,
            renderCell: (params) => renderClickableCell(params, 'label2'),
        },
        {
            field: 'count',
            headerName: 'Frequency',
            width: 110, // Slightly smaller to give more room
            type: 'number',
            align: 'center',
            headerAlign: 'center',
            valueFormatter: (value) => {
                if (value === null || value === undefined) return '0';
                const numValue = Number(value);
                if (isNaN(numValue)) return '0';
                return numValue.toLocaleString();
            },
        },
        {
            field: 'confidence',
            headerName: 'Confidence',
            width: 110, // Slightly smaller to give more room
            type: 'number',
            align: 'center',
            headerAlign: 'center',
            valueFormatter: (value) => {
                if (value === null || value === undefined) return '0%';
                const numValue = Number(value);
                if (isNaN(numValue)) return '0%';
                return `${(numValue * 100).toFixed(1)}%`;
            },
        },
        {
            field: 'support',
            headerName: 'Support',
            width: 110, // Slightly smaller to give more room
            type: 'number',
            align: 'center',
            headerAlign: 'center',
            valueFormatter: (value) => {
                if (value === null || value === undefined) return '0%';
                const numValue = Number(value);
                if (isNaN(numValue)) return '0%';
                return `${(numValue * 100).toFixed(1)}%`;
            },
        },
    ];

    const rowsWithIds = filteredRows.map((row, index) => ({
        id: index,
        label1: row.label1 || '',
        label2: row.label2 || '',
        count: row.count || 0,
        confidence: row.confidence || 0,
        support: row.support || 0,
    }));

    // Statistics
    const totalPairs = coOccurrencePairs?.length || 0;
    const filteredCount = filteredRows.length;
    const uniqueConcepts = new Set([
        ...filteredRows.flatMap(row => [row.label1, row.label2])
    ]).size;

    return (
        <Card sx={{ padding: "5px", width: '100%', maxWidth: '100%', margin: 0 }}>
        <Grid id="cooccurrence" container spacing={2} sx={{ flexGrow: 1, width: '100%', maxWidth: '100%', margin: 0 }}>
            <Grid item sx={{ "width":"100%", "display":"flex", "alignItems":"center" }}>
                <ExpandMore
                  expand={expanded}
                  onClick={handleExpandClick}
                  aria-expanded={expanded}
                  aria-label="show more"
                >
                <ExpandMoreIcon />
                </ExpandMore>
                <Typography variant="subtitle1" sx={{ fontWeight: 'bold' }}>Concept Co-occurrence</Typography>
                {highlightedLabel && (
                    <Chip 
                        label={`Exploring: ${highlightedLabel}`}
                        sx={{ 
                            marginLeft: 'auto', 
                            marginRight: '10px',
                            backgroundColor: '#06b2af',
                            color: 'white'
                        }}
                        onDelete={() => setHighlightedLabel("")}
                    />
                )}
            </Grid>
            <Collapse in={expanded} timeout="auto" unmountOnExit>
                <CardContent sx={{ padding: '16px', width: '100%' }}>
                    {/* Search and Filter */}
                    <Box sx={{ 
                        background: 'linear-gradient(135deg, rgba(6, 178, 175, 0.03), rgba(6, 178, 175, 0.08))',
                        padding: '20px',
                        borderRadius: '12px',
                        marginBottom: '20px',
                        border: '1px solid rgba(6, 178, 175, 0.1)',
                    }}>
                        <Typography variant="h6" sx={{ 
                            marginBottom: '15px', 
                            display: 'flex', 
                            alignItems: 'center', 
                            gap: '10px',
                            color: '#2c3e50',
                            fontSize: '1.1rem',
                            fontWeight: '600'
                        }}>
                            <SearchIcon color="primary" /> Search & Filter
                        </Typography>
                        
                        <TextField
                            label="Search Concepts"
                            variant="outlined"
                            fullWidth
                            size="small"
                            value={filterText}
                            onChange={(e) => setFilterText(e.target.value)}
                            placeholder="Search for specific concepts..."
                            sx={{
                                marginBottom: '15px',
                                '& .MuiOutlinedInput-root': {
                                    '&.Mui-focused fieldset': {
                                        borderColor: '#06b2af',
                                    },
                                },
                                '& .MuiInputLabel-root.Mui-focused': {
                                    color: '#06b2af',
                                },
                            }}
                        />
                        
                        <Box sx={{ display: 'flex', gap: '15px', flexWrap: 'wrap', alignItems: 'center' }}>
                            <FormControl size="small" sx={{ minWidth: 140 }}>
                                <InputLabel>Sort By</InputLabel>
                                <Select
                                    value={sortBy}
                                    label="Sort By"
                                    onChange={(e) => setSortBy(e.target.value)}
                                >
                                    <MenuItem value="count">Frequency ↓</MenuItem>
                                    <MenuItem value="confidence">Confidence ↓</MenuItem>
                                    <MenuItem value="support">Support ↓</MenuItem>
                                    <MenuItem value="alphabetical">Alphabetical A-Z</MenuItem>
                                </Select>
                            </FormControl>

                            <FormControl size="small" sx={{ minWidth: 140 }}>
                                <InputLabel>Focus</InputLabel>
                                <Select
                                    value={focusMode}
                                    label="Focus"
                                    onChange={(e) => setFocusMode(e.target.value)}
                                >
                                    <MenuItem value="all">All Pairs</MenuItem>
                                    <MenuItem value="gender">Gender-Related</MenuItem>
                                    <MenuItem value="age">Age-Related</MenuItem>
                                    <MenuItem value="profession">Profession-Related</MenuItem>
                                </Select>
                            </FormControl>

                            <TextField
                                label="Min Frequency"
                                type="number"
                                size="small"
                                value={minCount}
                                onChange={(e) => setMinCount(Number(e.target.value))}
                                sx={{ width: 120 }}
                                inputProps={{ min: 0 }}
                            />
                        </Box>
                    </Box>

                    {/* Stats */}
                    <Box sx={{ 
                        background: 'linear-gradient(135deg, rgba(6, 178, 175, 0.05), rgba(6, 178, 175, 0.1))',
                        padding: '12px 16px',
                        borderRadius: '8px',
                        marginBottom: '15px',
                        border: '1px solid rgba(6, 178, 175, 0.2)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                    }}>
                        <Typography variant="body2" sx={{ color: '#2c3e50', fontWeight: '500' }}>
                            <strong>Results:</strong> {filteredCount.toLocaleString()} of {totalPairs.toLocaleString()} pairs • {uniqueConcepts} unique concepts
                        </Typography>
                        <Box sx={{ display: 'flex', gap: '8px' }}>
                            {filterText && <Chip label={`Search: ${filterText}`} size="small" variant="outlined" />}
                            <Chip label={`Sort: ${sortBy}`} size="small" variant="outlined" />
                            {focusMode !== 'all' && <Chip label={`Focus: ${focusMode}`} size="small" variant="outlined" />}
                        </Box>
                    </Box>

                    {/* Data Table - FIXED CONTAINER */}
                    <Box sx={{ 
                        height: 420, 
                        width: '100%', 
                        margin: 0, 
                        padding: 0,
                        // CRITICAL: Force the container to respect its bounds
                        overflow: 'hidden',
                        '& .MuiDataGrid-root': {
                            border: '1px solid rgba(6, 178, 175, 0.2)',
                            borderRadius: '8px',
                            // CRITICAL: Ensure DataGrid respects container width
                            width: '100% !important',
                            maxWidth: '100% !important',
                            overflow: 'hidden !important',
                        }
                    }}>
                        <DataGrid
                            rows={rowsWithIds}
                            columns={columns}
                            pageSize={12}
                            rowsPerPageOptions={[12, 25, 50]}
                            disableSelectionOnClick
                            density="compact"
                            disableColumnResize={true} // CRITICAL: Disable column resizing
                            hideFooterSelectedRowCount
                            autoHeight={false}
                            checkboxSelection={false}
                            // CRITICAL: Additional props to control overflow
                            disableExtendRowFullWidth={true}
                            sx={{
                                // Remove all the complex width overrides - let flex handle it
                                '& .MuiDataGrid-main': {
                                    overflow: 'hidden !important',
                                },
                                '& .MuiDataGrid-virtualScroller': {
                                    overflow: 'hidden auto !important', // Allow vertical scroll only
                                },
                                '& .MuiDataGrid-row': {
                                    '&:hover': {
                                        backgroundColor: 'rgba(6, 178, 175, 0.03)',
                                    },
                                },
                                '& .MuiDataGrid-columnHeaders': {
                                    backgroundColor: 'rgba(6, 178, 175, 0.05)',
                                    borderBottom: '2px solid #06b2af',
                                    fontSize: '0.9rem',
                                    fontWeight: '600',
                                },
                                '& .MuiDataGrid-columnHeader': {
                                    display: 'flex',
                                    alignItems: 'center',
                                    justifyContent: 'center',
                                },
                                '& .MuiDataGrid-cell': {
                                    borderBottom: '1px solid rgba(6, 178, 175, 0.1)',
                                    fontSize: '0.875rem',
                                    display: 'flex',
                                    alignItems: 'center',
                                    justifyContent: 'center',
                                },
                                '& .MuiDataGrid-cell:focus': {
                                    outline: 'none',
                                },
                                '& .MuiDataGrid-columnHeader:focus': {
                                    outline: 'none',
                                },
                                '& .MuiDataGrid-columnSeparator': {
                                    display: 'none',
                                },
                                '& .MuiDataGrid-footerContainer': {
                                    borderTop: '1px solid rgba(6, 178, 175, 0.2)',
                                    backgroundColor: 'rgba(6, 178, 175, 0.02)',
                                },
                            }}
                        />
                    </Box>

                    {/* Help Tip */}
                    <Box sx={{ 
                        marginTop: '16px', 
                        padding: '12px', 
                        backgroundColor: 'rgba(6, 178, 175, 0.05)', 
                        borderRadius: '6px',
                        borderLeft: '3px solid #06b2af'
                    }}>
                        <Typography variant="body2" sx={{ color: '#2c3e50', fontSize: '0.875rem' }}>
                            <strong>Tip:</strong> Click concept labels to explore relationships • Use search for specific concepts • Try focus modes to investigate bias patterns
                        </Typography>
                    </Box>
                </CardContent>
            </Collapse>
        </Grid>
        </Card>
    );
};

export default CoOccurrence;