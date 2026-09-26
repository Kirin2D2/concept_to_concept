import * as React from 'react';
import Box from '@mui/material/Box';
import Card from '@mui/material/Card';
import Grid from '@mui/material/Grid2';
import Typography from '@mui/material/Typography';
import Button from '@mui/material/Button';

import AssociatedConcepts from './AssociatedConcepts';
// REMOVED: ConceptPersistence import
import CoOccurrence from './CoOccurrence';
import SurpriseScore from './SurpriseScore';
import ImageTileOne from './ImageTileOne';
import ImageTileTwo from './ImageTileTwo';
import ConceptComparison from './ConceptComparison';
import DetailedAnalytics from './DetailedAnalytics';  

const ProgressiveDashboard = () => {
  const [currentSection, setCurrentSection] = React.useState('overview');
  const [globalHighlightedLabel, setGlobalHighlightedLabel] = React.useState(null);

  // Clean color scheme - only teal and white
  const colors = {
    primary: '#06b2af',
    primaryLight: '#e0f7f7',
    text: '#2c3e50',
    textLight: '#6c757d',
    background: '#f8f9fa',
    border: '#e9ecef'
  };

  const sections = [
    { id: 'overview', number: 1, title: 'Overview', subtitle: 'Start Here' },
    { id: 'explore', number: 2, title: 'Explore', subtitle: 'Find Patterns' },
    { id: 'investigate', number: 3, title: 'Investigate', subtitle: 'Deep Dive' },
    { id: 'verify', number: 4, title: 'Verify', subtitle: 'See Images' }
  ];

  const handleSectionChange = (sectionId) => {
    setCurrentSection(sectionId);
  };

  return (
    <Box sx={{ 
      maxWidth: '1800px',
      width: '100%', // Ensure it doesn't exceed container
      margin: '10px auto', 
      background: 'white', 
      borderRadius: '20px', 
      overflow: 'hidden', 
      boxShadow: '0 20px 60px rgba(0,0,0,0.1)',
      // Add this to prevent horizontal overflow
      boxSizing: 'border-box'
    }}>
      {/* Header */}
      <Box sx={{ 
        background: 'white', 
        color: colors.text, 
        padding: '30px', 
        textAlign: 'center' 
      }}>
        <Typography variant="h3" sx={{ fontWeight: 300, marginBottom: '10px' }}>
          Concept 2 Concept Association
        </Typography>
        <Typography variant="h6" sx={{ opacity: 0.9, maxWidth: '600px', margin: '0 auto' }}>
          Discover and analyze how AI models associate concepts in generated images. 
          Uncover biases, patterns, and surprising relationships through interactive visualizations.
        </Typography>
      </Box>

      {/* Workflow Tabs */}
      <Box sx={{ display: 'flex', background: colors.background, borderBottom: `2px solid ${colors.border}` }}>
        {sections.map((section) => (
          <Button 
            key={section.id}
            onClick={() => handleSectionChange(section.id)}
            sx={{
              flex: 1,
              padding: '20px',
              textAlign: 'center',
              borderBottom: currentSection === section.id ? `3px solid ${colors.primary}` : '3px solid transparent',
              borderRadius: 0,
              background: currentSection === section.id ? 'white' : colors.background,
              color: currentSection === section.id ? colors.primary : colors.textLight,
              display: 'flex',
              flexDirection: 'column',
              alignItems: 'center',
              gap: '10px',
              '&:hover': {
                background: colors.border,
              }
            }}
          >
            <Box sx={{
              width: '30px',
              height: '30px',
              borderRadius: '50%',
              background: currentSection === section.id ? colors.primary : colors.textLight,
              color: 'white',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              fontWeight: 'bold',
              marginBottom: '10px'
            }}>
              {section.number}
            </Box>
            <Box>
              <Typography variant="subtitle1" sx={{ fontWeight: 'bold' }}>
                {section.title}
              </Typography>
              <Typography variant="caption">
                {section.subtitle}
              </Typography>
            </Box>
          </Button>
        ))}
      </Box>

      {/* Content Area */}
      <Box sx={{ 
        padding: '30px', 
        background: 'white',
        width: '100%',
        maxWidth: '100%',
        overflow: 'hidden', // Prevent content from overflowing
        boxSizing: 'border-box'
      }}>
        {/* Section 1: Overview - UPDATED TO SINGLE COLUMN */}
        {currentSection === 'overview' && (
          <Box>
            <Box sx={{ marginBottom: '30px', paddingBottom: '20px', borderBottom: `2px solid ${colors.primary}` }}>
              <Typography variant="h4" sx={{ color: colors.text, marginBottom: '10px' }}>
                Concept Overview
              </Typography>
              <Typography variant="body1" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                Get an overview of how frequently different concepts appear in your dataset. 
                Start here to identify interesting patterns worth investigating.
              </Typography>
            </Box>

            {/* CHANGED: Single column layout with only AssociatedConcepts */}
            <Grid container spacing={3} sx={{ marginBottom: '30px' }}>
              <Grid size={12}>
                <Card sx={{ 
                  padding: '25px', 
                  borderRadius: '15px', 
                  boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
                  borderTop: `4px solid ${colors.primary}`,
                  transition: 'all 0.3s ease',
                  '&:hover': {
                    transform: 'translateY(-5px)',
                    boxShadow: '0 15px 40px rgba(0,0,0,0.15)'
                  }
                }}>
                  <AssociatedConcepts 
                    globalHighlightedLabel={globalHighlightedLabel} 
                    setGlobalHighlightedLabel={setGlobalHighlightedLabel} 
                  />
                </Card>
              </Grid>
            </Grid>

            <Box sx={{ 
              background: 'white', 
              borderRadius: '10px', 
              padding: '20px', 
              marginTop: '30px',
              border: `1px solid ${colors.border}`,
              borderLeft: `4px solid ${colors.primary}`
            }}>
              <Typography variant="h6" sx={{ color: colors.text, marginBottom: '15px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                How to Use This Section
              </Typography>
              <Typography variant="body2" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                <strong>Start by choosing an anchor concept</strong> (like "person" or "doctor") to see what other concepts frequently appear with it. 
                Look for surprisingly high frequencies that might indicate biases.
              </Typography>
            </Box>
          </Box>
        )}

        {/* Section 2: Explore - CHANGED TO VERTICAL LAYOUT */}
        {currentSection === 'explore' && (
          <Box>
            <Box sx={{ marginBottom: '30px', paddingBottom: '20px', borderBottom: `2px solid ${colors.primary}` }}>
              <Typography variant="h4" sx={{ color: colors.text, marginBottom: '10px' }}>
                Explore Relationships
              </Typography>
              <Typography variant="body1" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                Discover which concepts appear together and find unexpected associations. 
                This is where you'll uncover the most interesting patterns and potential biases.
              </Typography>
            </Box>

            {/* VERTICAL LAYOUT: Co-occurrence on top */}
            <Grid container spacing={4} sx={{ marginBottom: '30px' }}>
              <Grid size={12}>
                <Card sx={{ 
                  padding: '25px', 
                  borderRadius: '15px', 
                  boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
                  borderTop: `4px solid ${colors.primary}`,
                  transition: 'all 0.3s ease',
                  width: '100%',
                  maxWidth: '100%',
                  overflow: 'hidden', // Prevent card content from overflowing
                  boxSizing: 'border-box',
                  '&:hover': {
                    transform: 'translateY(-5px)',
                    boxShadow: '0 15px 40px rgba(0,0,0,0.15)'
                  }
                }}>
                  <Box sx={{ 
                    width: '100%', 
                    maxWidth: '100%', 
                    overflow: 'hidden',
                    '& .MuiDataGrid-root': {
                      maxWidth: '100% !important',
                      overflow: 'hidden !important'
                    }
                  }}>
                    <CoOccurrence />
                  </Box>
                </Card>
              </Grid>
            </Grid>

            {/* VERTICAL LAYOUT: Surprise Score on bottom */}
            <Grid container spacing={4} sx={{ marginBottom: '30px' }}>
              <Grid size={12}>
                <Card sx={{ 
                  padding: '25px', 
                  borderRadius: '15px', 
                  boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
                  borderTop: `4px solid ${colors.primary}`,
                  transition: 'all 0.3s ease',
                  width: '100%',
                  maxWidth: '100%',
                  overflow: 'hidden',
                  boxSizing: 'border-box',
                  '&:hover': {
                    transform: 'translateY(-5px)',
                    boxShadow: '0 15px 40px rgba(0,0,0,0.15)'
                  }
                }}>
                  <Box sx={{ 
                    width: '100%', 
                    maxWidth: '100%', 
                    overflow: 'hidden' 
                  }}>
                    <SurpriseScore />
                  </Box>
                </Card>
              </Grid>
            </Grid>

            <Box sx={{ 
              background: 'white', 
              borderRadius: '10px', 
              padding: '20px', 
              marginTop: '30px',
              border: `1px solid ${colors.border}`,
              borderLeft: `4px solid ${colors.primary}`
            }}>
              <Typography variant="h6" sx={{ color: colors.text, marginBottom: '15px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                Finding Interesting Patterns
              </Typography>
              <Typography variant="body2" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                <strong>Click on concept labels</strong> in the co-occurrence table to instantly explore that concept's relationships. 
                <strong>Use the search</strong> to quickly find specific concepts you're investigating. 
                Look for high-frequency pairs that seem biased (like "doctor + man") or surprising disconnections in the surprise scores.
              </Typography>
            </Box>
          </Box>
        )}

        {/* Section 3: Investigate */}
        {currentSection === 'investigate' && (
          <Box>
            <Box sx={{ marginBottom: '30px', paddingBottom: '20px', borderBottom: `2px solid ${colors.primary}` }}>
              <Typography variant="h4" sx={{ color: colors.text, marginBottom: '10px' }}>
                Deep Investigation
              </Typography>
              <Typography variant="body1" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                Dive deeper into specific concepts and relationships. Compare different concepts side-by-side and analyze their patterns in detail.
              </Typography>
            </Box>

            <Grid container spacing={3} sx={{ 
              marginBottom: '50px',
              display: 'flex',
              flexWrap: 'wrap'
            }}>
              <Grid size={6}>
                <Box sx={{ 
                  '& .MuiCard-root': { 
                    height: 'auto !important',
                    minHeight: 'auto !important'
                  }
                }}>
                  <ConceptComparison />
                </Box>
              </Grid>
              <Grid size={6}>
                <Box sx={{ 
                  '& .MuiCard-root': { 
                    height: 'auto !important',
                    minHeight: 'auto !important'
                  }
                }}>
                  <DetailedAnalytics />
                </Box>
              </Grid>
            </Grid>

            <Box sx={{ 
              background: 'white', 
              borderRadius: '10px', 
              padding: '20px', 
              marginTop: '30px',
              border: `1px solid ${colors.border}`,
              borderLeft: `4px solid ${colors.primary}`
            }}>
              <Typography variant="h6" sx={{ color: colors.text, marginBottom: '15px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                Advanced Investigation Tips
              </Typography>
              <Typography variant="body2" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                <strong>Concept Comparison:</strong> Select concepts that you suspect might show bias (like "doctor" vs "nurse") to reveal differences in their association patterns. 
                <strong>Analytics Dashboard:</strong> Use the comprehensive statistics to identify data quality issues and export findings for presentations or reports.
              </Typography>
            </Box>
          </Box>
        )}

        {/* Section 4: Verify */}
        {currentSection === 'verify' && (
          <Box>
            <Box sx={{ marginBottom: '30px', paddingBottom: '20px', borderBottom: `2px solid ${colors.primary}` }}>
              <Typography variant="h4" sx={{ color: colors.text, marginBottom: '10px' }}>
                Visual Verification
              </Typography>
              <Typography variant="body1" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                See the actual images behind your data. Verify that concept detections make sense and explore which prompts generate specific concepts.
              </Typography>
            </Box>

            <Grid container spacing={3} sx={{ marginBottom: '30px' }}>
              <Grid size={6}>
                <Card sx={{ 
                  padding: '25px', 
                  borderRadius: '15px', 
                  boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
                  borderTop: `4px solid ${colors.primary}`,
                  transition: 'all 0.3s ease',
                  '&:hover': {
                    transform: 'translateY(-5px)',
                    boxShadow: '0 15px 40px rgba(0,0,0,0.15)'
                  }
                }}>
                  <ImageTileOne />
                </Card>
              </Grid>
              <Grid size={6}>
                <Card sx={{ 
                  padding: '25px', 
                  borderRadius: '15px', 
                  boxShadow: '0 10px 30px rgba(0,0,0,0.1)',
                  borderTop: `4px solid ${colors.primary}`,
                  transition: 'all 0.3s ease',
                  '&:hover': {
                    transform: 'translateY(-5px)',
                    boxShadow: '0 15px 40px rgba(0,0,0,0.15)'
                  }
                }}>
                  <ImageTileTwo />
                </Card>
              </Grid>
            </Grid>

            <Box sx={{ 
              background: 'white', 
              borderRadius: '10px', 
              padding: '20px', 
              marginTop: '30px',
              border: `1px solid ${colors.border}`,
              borderLeft: `4px solid ${colors.primary}`
            }}>
              <Typography variant="h6" sx={{ color: colors.text, marginBottom: '15px', display: 'flex', alignItems: 'center', gap: '10px' }}>
                Verifying Your Findings
              </Typography>
              <Typography variant="body2" sx={{ color: colors.textLight, lineHeight: 1.6 }}>
                <strong>Visual verification is crucial!</strong> Use this section to confirm that interesting patterns you found in the data actually make sense when you look at the images. 
                Check if concept detections are accurate and explore which specific prompts generate the concepts you're investigating.
              </Typography>
            </Box>
          </Box>
        )}
      </Box>
    </Box>
  );
};

export default ProgressiveDashboard;