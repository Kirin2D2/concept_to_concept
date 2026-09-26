import * as React from "react";
import * as d3 from "d3";

import { useModelState } from "@anywidget/react";

import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Collapse from '@mui/material/Collapse';
import Grid from '@mui/material/Grid2';
import Typography from '@mui/material/Typography';
import Box from '@mui/material/Box';

import { FormControl, InputLabel, Slider, IconButton } from "@mui/material";
import { styled } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import SettingsIcon from '@mui/icons-material/Settings';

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

// Professional DataTable component for SurpriseScore
const ProfessionalDataTable = ({ data = [] }) => {
  const [page, setPage] = React.useState(0);
  const [rowsPerPage, setRowsPerPage] = React.useState(8);

  const handleChangePage = (event, newPage) => {
    setPage(newPage);
  };

  const visibleRows = data.slice(page * rowsPerPage, page * rowsPerPage + rowsPerPage);

  return (
    <Box sx={{ width: '100%', margin: 0, padding: 0 }}>
      {/* Table Header */}
      <Box sx={{ 
        display: 'grid', 
        gridTemplateColumns: '1fr 1fr 1fr',
        gap: '0px',
        padding: '12px 16px',
        backgroundColor: 'rgba(6, 178, 175, 0.05)',
        borderRadius: '8px 8px 0 0',
        border: '1px solid rgba(6, 178, 175, 0.2)',
        borderBottom: '2px solid #06b2af',
        width: '100%'
      }}>
        <Typography variant="subtitle2" sx={{ fontWeight: '600', color: '#2c3e50', textAlign: 'center' }}>
          Primary Concept
        </Typography>
        <Typography variant="subtitle2" sx={{ fontWeight: '600', color: '#2c3e50', textAlign: 'center' }}>
          Secondary Concept
        </Typography>
        <Typography variant="subtitle2" sx={{ fontWeight: '600', color: '#2c3e50', textAlign: 'center' }}>
          CLIP Similarity
        </Typography>
      </Box>

      {/* Table Body */}
      <Box sx={{ 
        border: '1px solid rgba(6, 178, 175, 0.2)',
        borderTop: 'none',
        borderRadius: '0 0 8px 8px',
        overflow: 'hidden',
        width: '100%'
      }}>
        {visibleRows.map((row, index) => (
          <Box 
            key={index}
            sx={{ 
              display: 'grid', 
              gridTemplateColumns: '1fr 1fr 1fr',
              gap: '0px',
              padding: '12px 16px',
              borderBottom: index < visibleRows.length - 1 ? '1px solid rgba(6, 178, 175, 0.1)' : 'none',
              backgroundColor: index % 2 === 0 ? 'white' : 'rgba(6, 178, 175, 0.02)',
              '&:hover': {
                backgroundColor: 'rgba(6, 178, 175, 0.05)',
              },
              transition: 'background-color 0.2s ease',
              alignItems: 'center',
              width: '100%'
            }}
          >
            <Typography variant="body2" sx={{ 
              fontWeight: '500',
              color: '#2c3e50',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              textAlign: 'center'
            }}>
              {row.label1}
            </Typography>
            <Typography variant="body2" sx={{ 
              fontWeight: '500',
              color: '#2c3e50',
              overflow: 'hidden',
              textOverflow: 'ellipsis',
              whiteSpace: 'nowrap',
              textAlign: 'center'
            }}>
              {row.label2}
            </Typography>
            <Typography variant="body2" sx={{ 
              textAlign: 'center',
              fontWeight: '600',
              // Use teal color scheme instead of red/orange/green
              color: '#06b2af'
            }}>
              {row.distance?.toFixed(3) || '0.000'}
            </Typography>
          </Box>
        ))}
      </Box>

      {/* Pagination */}
      <Box sx={{ 
        display: 'flex', 
        justifyContent: 'space-between', 
        alignItems: 'center', 
        padding: '12px 16px',
        backgroundColor: 'rgba(6, 178, 175, 0.02)',
        borderTop: '1px solid rgba(6, 178, 175, 0.1)',
        fontSize: '0.875rem',
        width: '100%'
      }}>
        <Typography variant="caption" sx={{ color: '#6c757d' }}>
          Showing {page * rowsPerPage + 1}-{Math.min((page + 1) * rowsPerPage, data.length)} of {data.length}
        </Typography>
        
        <Box sx={{ display: 'flex', gap: '8px' }}>
          <IconButton 
            size="small" 
            onClick={(e) => handleChangePage(e, page - 1)}
            disabled={page === 0}
            sx={{ color: '#06b2af' }}
          >
            ‹
          </IconButton>
          <Typography variant="caption" sx={{ 
            alignSelf: 'center', 
            minWidth: '60px', 
            textAlign: 'center',
            color: '#2c3e50'
          }}>
            Page {page + 1} of {Math.ceil(data.length / rowsPerPage)}
          </Typography>
          <IconButton 
            size="small" 
            onClick={(e) => handleChangePage(e, page + 1)}
            disabled={page >= Math.ceil(data.length / rowsPerPage) - 1}
            sx={{ color: '#06b2af' }}
          >
            ›
          </IconButton>
        </Box>
      </Box>
    </Box>
  );
};

const SurpriseScore = () => {
    const [distances, setDistances] = useModelState("distances");
    const [labelToIndex, setLabelToIndex] = useModelState("label_to_index");
    const [threshold, setThreshold] = useModelState("filter_threshold");
    const [filteredPairs, setFilteredPairs] = useModelState("filtered_pairs");

    const [table, setTable] = React.useState([]);

    const [expanded, setExpanded] = React.useState(true);

    const handleExpandClick = () => {
        setExpanded(!expanded);
    };

    function handleThresholdChange(e, v) {
        setThreshold(v);
    }

    React.useEffect(() => {
        let newTable = [];
        for (let p of filteredPairs) {
            let label1 = p.label1;
            let label2 = p.label2;
            let index1 = labelToIndex[label1];
            let index2 = labelToIndex[label2];
            let distance = distances[index1][index2];

            newTable.push({
                "label1": label1,
                "label2": label2,
                "index1": index1,
                "index2": index2,
                "distance": distance
            });
        }
        setTable(newTable);
    }, [filteredPairs, labelToIndex, distances])

    return (
        <Card sx={{ padding: "5px", width: '100%', maxWidth: '100%', margin: 0 }}>
        <Grid id="surprisescore" container spacing={2} sx={{ flexGrow: 1, width: '100%', maxWidth: '100%', margin: 0 }}>
            <Grid item sx={{ "width":"100%", "display":"flex", "alignItems":"center" }}>
                <ExpandMore
                  expand={expanded}
                  onClick={handleExpandClick}
                  aria-expanded={expanded}
                  aria-label="show more"
                >
                <ExpandMoreIcon />
                </ExpandMore>
                <Typography variant="subtitle1" sx={{ fontWeight: 'bold' }}>Concept CLIP Text Similarity</Typography>
            </Grid>
            <Collapse in={expanded} timeout="auto" unmountOnExit>
                <CardContent sx={{ width: "100%", padding: '16px' }}>
                    <Grid item sx={{ width: '100%' }}>
                        {/* Threshold Control */}
                        <Box sx={{ 
                            backgroundColor: 'rgba(6, 178, 175, 0.05)', 
                            padding: '16px', 
                            borderRadius: '8px',
                            marginBottom: '20px',
                            border: '1px solid rgba(6, 178, 175, 0.1)',
                            width: '100%'
                        }}>
                            <Typography variant="subtitle2" sx={{ 
                                marginBottom: '12px',
                                fontWeight: '600',
                                color: '#2c3e50'
                            }}>
                                Similarity Threshold: {threshold?.toFixed(3) || '0.000'}
                            </Typography>
                            <Slider
                                value={threshold}
                                onChange={handleThresholdChange}
                                valueLabelDisplay="auto"
                                valueLabelFormat={(value) => value.toFixed(3)}
                                min={0}
                                max={1}
                                step={0.001}
                                sx={{
                                    color: '#06b2af',
                                    '& .MuiSlider-thumb': {
                                        backgroundColor: '#06b2af',
                                    },
                                    '& .MuiSlider-track': {
                                        backgroundColor: '#06b2af',
                                    },
                                    '& .MuiSlider-rail': {
                                        backgroundColor: 'rgba(6, 178, 175, 0.2)',
                                    },
                                }}
                            />
                            <Typography variant="caption" sx={{ color: '#6c757d', fontSize: '0.8rem' }}>
                                Higher values indicate more similar concept pairs based on CLIP text embeddings
                            </Typography>
                        </Box>

                        {/* Removed the problematic heatmap for now - can be re-added later if needed */}

                        {/* Professional Data Table */}
                        <ProfessionalDataTable data={table} />

                        {/* Info Panel */}
                        <Box sx={{ 
                            marginTop: '16px', 
                            padding: '12px', 
                            backgroundColor: 'rgba(6, 178, 175, 0.05)', 
                            borderRadius: '6px',
                            borderLeft: '3px solid #06b2af',
                            width: '100%'
                        }}>
                            <Typography variant="body2" sx={{ color: '#2c3e50', fontSize: '0.875rem' }}>
                                <strong>About CLIP Text Similarity:</strong> A coarse way to determine concept similarities between concepts. If similarity score is small, it is less semantically similar
                            </Typography>
                        </Box>
                    </Grid>
                </CardContent>
            </Collapse>
        </Grid>
        </Card>
    );
};

export default SurpriseScore;