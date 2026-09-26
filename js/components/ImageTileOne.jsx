import React, {useRef, useState, useEffect} from 'react'
import { useModelState } from "@anywidget/react";

import Button from '@mui/material/Button';
import Grid from '@mui/material/Grid2';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';
import Box from '@mui/material/Box';
import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import SearchIcon from '@mui/icons-material/Search';
import ImageIcon from '@mui/icons-material/Image';

import ImageVis from "./ImageVis";
import PromptTable from "./PromptTable";

const ImageTileOne = () => {
  
	const [images, setImages] = useModelState("images_one"); 
	const [interest, setInterest] = useModelState("concept_one");
	const [prompts, setPrompts] = useModelState("prompts_one");

  const [flattenPrompts, setFlattenPrompts] = useState([]);
	const [tempInterest, setTempInterest] = useState(interest);

	useEffect(() => {
		setTempInterest(interest);
	}, [interest])

	function handleSearch() {
		setInterest(tempInterest);
	}

  useEffect(() => {
    const newFlattenPrompts = Object.keys(prompts || {}).map(d => {
      let newD = {}
      newD.prompt = d;
      newD.count = prompts[d];
      return newD
    })
    setFlattenPrompts(newFlattenPrompts);
  }, [prompts])

  return (
    <Box sx={{ width: '100%' }}>
      {/* Header with Search */}
      <Box sx={{ 
        marginBottom: '20px', 
        padding: '20px',
        background: 'linear-gradient(135deg, rgba(6, 178, 175, 0.03), rgba(6, 178, 175, 0.08))',
        borderRadius: '12px',
        border: '1px solid rgba(6, 178, 175, 0.1)'
      }}>
        <Typography variant="h6" sx={{ 
          marginBottom: '15px', 
          display: 'flex', 
          alignItems: 'center', 
          gap: '10px',
          color: '#2c3e50',
          fontWeight: '600'
        }}>
          Search Images by Concept
        </Typography>
        
        <Box sx={{ display: 'flex', gap: '15px', alignItems: 'flex-end' }}>
          <TextField
            label="Concept to Search"
            value={tempInterest}
            fullWidth
            size="small"
            onChange={(event) => {setTempInterest(event.target.value)}}
            placeholder="e.g., elderly, doctor, woman..."
            sx={{
              flex: 1,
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
          <Button
            variant="contained"
            onClick={() => handleSearch()}
            startIcon={<SearchIcon />}
            sx={{
              backgroundColor: '#06b2af',
              minWidth: '140px',
              height: '40px',
              '&:hover': {
                backgroundColor: 'rgba(6, 178, 175, 0.9)',
              }
            }}
          >
            Search
          </Button>
        </Box>
      </Box>

      {/* Images Grid */}
      <Box sx={{ marginBottom: '25px' }}>
        <Typography variant="h6" sx={{ 
          marginBottom: '15px', 
          color: '#2c3e50',
          fontWeight: '600',
          display: 'flex',
          alignItems: 'center',
          gap: '10px'
        }}>
          Generated Images ({images?.length || 0} found)
        </Typography>
        
        <Box sx={{ 
          display: 'grid',
          gridTemplateColumns: 'repeat(5, 1fr)',
          gridTemplateRows: 'repeat(2, minmax(130px, auto))', // Use minmax for flexible height
          gap: '6px',
          padding: '8px',
          backgroundColor: '#f8f9fa',
          borderRadius: '8px',
          border: '1px solid #e9ecef',
          width: '100%',
          maxWidth: '750px',
          margin: '0 auto',
          // Remove any default margins/padding that might cause spacing issues
          boxSizing: 'border-box'
        }}>
          {images && images.length > 0 ? (
            images.slice(0, 10).map((im, index) => (
              <Box key={index} sx={{ 
                width: '100%',
                height: '100%',
                minHeight: '130px', // Ensure minimum height
                position: 'relative',
                overflow: 'hidden',
                borderRadius: '4px',
                border: '1px solid #ddd',
                transition: 'all 0.2s ease',
                display: 'flex', // Add flex to ensure proper alignment
                alignItems: 'stretch', // Stretch to fill container
                '&:hover': {
                  transform: 'scale(1.02)',
                  boxShadow: '0 2px 8px rgba(6, 178, 175, 0.2)',
                  borderColor: '#06b2af'
                },
                // More specific styling for the ImageVis component
                '& > *': { // Target direct children
                  position: 'absolute',
                  top: '0',
                  left: '0',
                  right: '0',
                  bottom: '0',
                  width: '100%',
                  height: '100%',
                  margin: '0', // Remove any default margins
                  padding: '0', // Remove any default padding
                },
                '& svg, & img': {
                  position: 'absolute',
                  top: '0',
                  left: '0',
                  width: '100%',
                  height: '100%',
                  objectFit: 'cover',
                  display: 'block', // Remove inline spacing
                  margin: '0',
                  padding: '0'
                }
              }}>
                <ImageVis image={im} />
              </Box>
            ))
          ) : (
            <Box sx={{ 
              gridColumn: '1 / -1',
              gridRow: '1 / -1', // Span all rows too
              display: 'flex', 
              flexDirection: 'column',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '40px',
              color: '#6c757d',
              textAlign: 'center',
              minHeight: '260px' // Match the total grid height
            }}>
              <Typography variant="h6" sx={{ marginBottom: '8px', color: '#6c757d' }}>
                No Images Found
              </Typography>
              <Typography variant="body2" sx={{ color: '#6c757d' }}>
                Search for a concept to see generated images
              </Typography>
            </Box>
          )}
        </Box>
      </Box>

      {/* Prompts Analysis */}
      <PromptTable prompts={flattenPrompts} />
    </Box>
  )
}

export default ImageTileOne;