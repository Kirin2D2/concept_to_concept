import React, { useState } from "react";
import { useModelState } from '@anywidget/react';

import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Collapse from '@mui/material/Collapse';
import Grid from '@mui/material/Grid2';
import Typography from '@mui/material/Typography';
import Box from '@mui/material/Box';
import Chip from '@mui/material/Chip';

import { IconButton } from "@mui/material";
import { styled } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import BarChartIcon from '@mui/icons-material/BarChart';
import TextSnippetIcon from '@mui/icons-material/TextSnippet';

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

// Professional DataTable component for Prompts
const ProfessionalPromptTable = ({ data = [] }) => {
  const [page, setPage] = React.useState(0);
  const [rowsPerPage, setRowsPerPage] = React.useState(10);

  const handleChangePage = (event, newPage) => {
    setPage(newPage);
  };

  // ADDED: Sort data by frequency (count) in descending order (highest first)
  const sortedData = [...data].sort((a, b) => (b.count || 0) - (a.count || 0));

  const visibleRows = sortedData.slice(page * rowsPerPage, page * rowsPerPage + rowsPerPage);

  return (
    <Box>
      {/* Table Header */}
      <Box sx={{ 
        display: 'grid', 
        gridTemplateColumns: '1fr 120px', // REMOVED: Third column for Visual
        gap: '12px',
        padding: '12px 16px',
        backgroundColor: 'rgba(6, 178, 175, 0.05)',
        borderRadius: '8px 8px 0 0',
        border: '1px solid rgba(6, 178, 175, 0.2)',
        borderBottom: '2px solid #06b2af'
      }}>
        <Typography variant="subtitle2" sx={{ fontWeight: '600', color: '#2c3e50' }}>
          Prompt Description
        </Typography>
        <Typography variant="subtitle2" sx={{ fontWeight: '600', color: '#2c3e50', textAlign: 'center' }}>
          Frequency ↓
        </Typography>
        {/* REMOVED: Visual column header */}
      </Box>

      {/* Table Body */}
      <Box sx={{ 
        border: '1px solid rgba(6, 178, 175, 0.2)',
        borderTop: 'none',
        borderRadius: '0 0 8px 8px',
        overflow: 'hidden'
      }}>
        {visibleRows.map((row, index) => (
          <Box 
            key={index}
            sx={{ 
              display: 'grid', 
              gridTemplateColumns: '1fr 120px', // REMOVED: Third column for Visual
              gap: '12px',
              padding: '12px 16px',
              borderBottom: index < visibleRows.length - 1 ? '1px solid rgba(6, 178, 175, 0.1)' : 'none',
              backgroundColor: index % 2 === 0 ? 'white' : 'rgba(6, 178, 175, 0.02)',
              '&:hover': {
                backgroundColor: 'rgba(6, 178, 175, 0.05)',
              },
              transition: 'background-color 0.2s ease',
              alignItems: 'center'
            }}
          >
            {/* Prompt Text */}
            <Box sx={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <Typography variant="body2" sx={{ 
                fontWeight: '500',
                color: '#2c3e50',
                lineHeight: 1.4,
                wordBreak: 'break-word'
              }}>
                {row.prompt}
              </Typography>
            </Box>
            
            {/* Count with Badge */}
            <Box sx={{ display: 'flex', justifyContent: 'center' }}>
              <Chip 
                label={row.count || 0}
                size="small"
                sx={{
                  backgroundColor: '#06b2af',
                  color: 'white',
                  fontWeight: '600',
                  minWidth: '45px'
                }}
              />
            </Box>
            
            {/* REMOVED: Visual Bar section */}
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
        fontSize: '0.875rem'
      }}>
        <Typography variant="caption" sx={{ color: '#6c757d' }}>
          Showing {page * rowsPerPage + 1}-{Math.min((page + 1) * rowsPerPage, sortedData.length)} of {sortedData.length} prompts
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
            minWidth: '80px', 
            textAlign: 'center',
            color: '#2c3e50'
          }}>
            Page {page + 1} of {Math.ceil(sortedData.length / rowsPerPage)}
          </Typography>
          <IconButton 
            size="small" 
            onClick={(e) => handleChangePage(e, page + 1)}
            disabled={page >= Math.ceil(sortedData.length / rowsPerPage) - 1}
            sx={{ color: '#06b2af' }}
          >
            ›
          </IconButton>
        </Box>
      </Box>
    </Box>
  );
};

const PromptTable = ({prompts=[]}) => {
    const [expanded, setExpanded] = React.useState(true);

    const handleExpandClick = () => {
        setExpanded(!expanded);
    };

    // Calculate statistics using sorted data
    const sortedPrompts = [...prompts].sort((a, b) => (b.count || 0) - (a.count || 0));
    const totalPrompts = sortedPrompts.length;
    const totalGenerations = sortedPrompts.reduce((sum, item) => sum + (item.count || 0), 0);
    const avgPerPrompt = totalPrompts > 0 ? (totalGenerations / totalPrompts).toFixed(1) : 0;

    return (
        <Box sx={{ width: '100%' }}>
            {/* Header */}
            <Box sx={{ "width":"100%", "display":"flex", "alignItems":"center", marginBottom: '16px' }}>
                <ExpandMore
                  expand={expanded}
                  onClick={handleExpandClick}
                  aria-expanded={expanded}
                  aria-label="show more"
                >
                <ExpandMoreIcon />
                </ExpandMore>
                <Typography variant="h6" sx={{ 
                    fontWeight: 'bold', 
                    color: '#2c3e50',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '10px'
                }}>
                    Prompt Analysis
                </Typography>
            </Box>

            <Collapse in={expanded} timeout="auto" unmountOnExit>
                <Box>
                    {/* Statistics Summary */}
                    <Box sx={{ 
                        display: 'flex', 
                        gap: '20px', 
                        marginBottom: '20px',
                        padding: '16px',
                        backgroundColor: 'rgba(6, 178, 175, 0.05)',
                        borderRadius: '8px',
                        border: '1px solid rgba(6, 178, 175, 0.1)'
                    }}>
                        <Box sx={{ textAlign: 'center' }}>
                            <Typography variant="h6" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                {totalPrompts}
                            </Typography>
                            <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                Unique Prompts
                            </Typography>
                        </Box>
                        <Box sx={{ textAlign: 'center' }}>
                            <Typography variant="h6" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                {totalGenerations.toLocaleString()}
                            </Typography>
                            <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                Total Generations
                            </Typography>
                        </Box>
                        <Box sx={{ textAlign: 'center' }}>
                            <Typography variant="h6" sx={{ color: '#06b2af', fontWeight: '700' }}>
                                {avgPerPrompt}
                            </Typography>
                            <Typography variant="caption" sx={{ color: '#6c757d' }}>
                                Avg per Prompt
                            </Typography>
                        </Box>
                    </Box>

                    {/* Professional Data Table - now receives original data but sorts internally */}
                    <ProfessionalPromptTable data={prompts} />


                </Box>
            </Collapse>
        </Box>
    );
};

export default PromptTable;