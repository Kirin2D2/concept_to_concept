import * as React from "react";
import { useModelState } from "@anywidget/react";

import Card from '@mui/material/Card';
import CardContent from '@mui/material/CardContent';
import Collapse from '@mui/material/Collapse';
import Grid from '@mui/material/Grid2';
import Select from '@mui/material/Select';
import Slider from '@mui/material/Slider';
import TextField from '@mui/material/TextField';
import Typography from '@mui/material/Typography';

import { MenuItem, InputLabel, FormControl, IconButton, Popper, Paper, ClickAwayListener } from "@mui/material";
import { styled } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import SettingsIcon from '@mui/icons-material/Settings';

import { BarChart } from '@mui/x-charts/BarChart';

import './AssociatedConcepts.css';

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

const AssociatedConcepts = ({ globalHighlightedLabel, setGlobalHighlightedLabel }) => {
    const [anchorConcept, setAnchorConcept] = useModelState("anchor_concept");
    const [axisOfVariation, setAxisOfVariation] = useModelState("axis_of_variation");
    const [axesOfVariation, setAxesOfVariation] = useModelState("axes_of_variation");
    const [anchorConceptsData, setAnchorConceptsData] = useModelState("associated_concepts_data");
    const [highlightedItem, setHighLightedItem] = React.useState(null);

    const [itemNb, setItemNb] = React.useState(5);
    const [anchorEl, setAnchorEl] = React.useState(null);
    const selectOpen = React.useRef(false);

    const [expanded, setExpanded] = React.useState(true);

    const handleExpandClick = () => {
        setExpanded(!expanded);
    };

    const onItemClick = (event, barItemIdentifier) => {
        console.log("barItemIdentifier", barItemIdentifier);
        const item = categories?.[barItemIdentifier?.dataIndex];
        if (!item) return;
        setGlobalHighlightedLabel(item);
    }

    React.useEffect(() => {
        if (!globalHighlightedLabel) setHighLightedItem(null);
        else {
            // find index of globalHighlightedLabel in categories
            const index = categories.indexOf(globalHighlightedLabel);
            setHighLightedItem({ dataIndex: index, seriesId: 'sync' });
        }
    }, [globalHighlightedLabel])

    // Add safety checks for data
    const categories = anchorConceptsData ? Object.keys(anchorConceptsData) : [];
    const dataValues = anchorConceptsData ? Object.values(anchorConceptsData) : [];

    const handleItemNbChange = (event, newValue) => {
        if (typeof newValue === 'number') {
            setItemNb(newValue);
        }
    };

    const handleSettingsClick = (event) => {
        setAnchorEl(anchorEl ? null : event.currentTarget);
    };

    const handleClickAway = (event) => {
        if (selectOpen.current) {
            return;
        }
        setAnchorEl(null);
    };

    const handleSelectOpen = () => {
        selectOpen.current = true;
    };

    const handleSelectClose = () => {
        selectOpen.current = false;
    };

    const open = Boolean(anchorEl);
    const id = open ? 'settings-popper' : undefined;

    return (
        <Card sx={{"padding":"5px"}}>
        <Grid id="associatedConcepts" container spacing={0} m={0} p={0} sx={{ flexGrow: 1 }} flexDirection="column" justifyContent="start" alignItems="start">
            <Grid sx={{ "width":"100%", "display":"flex", "alignItems":"center" }}>
                <ExpandMore
                  expand={expanded}
                  onClick={handleExpandClick}
                  aria-expanded={expanded}
                  aria-label="show more"
                >
                <ExpandMoreIcon />
                </ExpandMore>
                <IconButton onClick={handleSettingsClick} aria-label="settings">
                    <SettingsIcon />
                </IconButton>
                <Grid size={11} m={0} p={0} container justifyContent="center" alignItems="center">
                    <Typography variant="subtitle1"><b>Anchor Concept:</b> {(axisOfVariation + ' ' + anchorConcept).trim()}</Typography>
                </Grid>
            </Grid>
            <Collapse in={expanded} timeout="auto" unmountOnExit>
                <CardContent sx={{width:"100%"}}>
                    <Grid m={0} p={0} container >
                        <Popper id={id} open={open} anchorEl={anchorEl} placement="bottom-start">
                            <ClickAwayListener onClickAway={handleClickAway}>
                                <Paper sx={{ p: 2, minWidth: 300 }}>
                                    <FormControl fullWidth sx={{ mb: 2 }}>
                                        <InputLabel id="select-axis-of-variation-label">Axis of Variation</InputLabel>
                                        <Select
                                            labelId="select-axis-of-variation-label"
                                            label="Axis of Variation"
                                            id="select-axis-of-variation"
                                            value={axisOfVariation || ''}
                                            onChange={(event) => setAxisOfVariation(event.target.value)}
                                            onOpen={handleSelectOpen}
                                            onClose={handleSelectClose}
                                        >
                                            {(axesOfVariation || []).map((axis, index) => (
                                                <MenuItem key={index} value={axis}>{axis}</MenuItem>
                                            ))}
                                        </Select>
                                    </FormControl>
                                    <TextField
                                        label="Anchor Concept"
                                        value={anchorConcept || ''}
                                        fullWidth
                                        onChange={(event) => setAnchorConcept(event.target.value)}
                                        sx={{ mb: 2 }}
                                    />
                                    <Typography id="input-item-number" gutterBottom>
                                        Number of items
                                    </Typography>
                                    <Slider
                                        value={itemNb}
                                        onChange={handleItemNbChange}
                                        valueLabelDisplay="auto"
                                        min={1}
                                        max={Math.max(1, categories.length)} // Prevent max from being 0
                                        aria-labelledby="input-item-number"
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
                                </Paper>
                            </ClickAwayListener>
                        </Popper>
                    </Grid>

                    <Grid m={0} p={0} sx={{ height: '300px', width: '100%' }} >
                        {categories.length > 0 && dataValues.length > 0 ? (
                            <BarChart
                                width={800} // Add explicit width
                                xAxis={[
                                    {
                                        id: 'barCategories',
                                        data: categories.slice(0, itemNb),
                                        scaleType: 'band',
                                    },
                                ]}
                                yAxis={[
                                    {
                                        min: 0,
                                        max: 1, // Keep the original max
                                    },
                                ]}
                                series={[
                                    {
                                        data: dataValues.slice(0, itemNb).map(item => Number(item) * 10), // Keep the original *10
                                        highlightScope: { highlight: 'item', fade: 'global' },
                                        id: 'sync',
                                        color: '#06b2af',
                                        valueFormatter: (v, { dataIndex }) => {
                                            const label = categories[dataIndex];
                                            return (
                                                <React.Fragment>
                                                    <Typography sx={{ ml: 2 }} fontWeight="light">{label}</Typography>
                                                    <Typography sx={{ ml: 2 }}>{v}</Typography>
                                                </React.Fragment>
                                            );
                                        },
                                    },
                                ]}
                                height={300}
                                margin={{ top: 10, bottom: 20, left: 30, right: 20 }} // Keep original margins
                                padding={{ top: 0, bottom: 0, left: 20, right: 20 }}
                                title={axisOfVariation}
                                highlightedItem={highlightedItem}
                                onItemClick={onItemClick}
                                tooltip={{ trigger: 'item' }}
                                onClick={(e) => {
                                    if (e.target.nodeName !== 'rect') {
                                        setGlobalHighlightedLabel(null);
                                    }
                                }}
                                colors={['#06b2af']}
                            />
                        ) : (
                            <div style={{ 
                                height: '300px', 
                                display: 'flex', 
                                flexDirection: 'column',
                                alignItems: 'center', 
                                justifyContent: 'center',
                                border: '2px dashed #06b2af',
                                borderRadius: '8px',
                                color: '#6c757d',
                                padding: '20px'
                            }}>
                                <Typography variant="body2" style={{ marginBottom: '10px' }}>
                                    No data available for chart
                                </Typography>
                                <Typography variant="caption" style={{ textAlign: 'center' }}>
                                    Categories: {categories.length}<br/>
                                    Data Values: {dataValues.length}<br/>
                                    Anchor Concept: {anchorConcept || 'Not set'}<br/>
                                    Axis: {axisOfVariation || 'Not set'}
                                </Typography>
                            </div>
                        )}
                    </Grid>
                </CardContent>
            </Collapse>
        </Grid>
        </Card>
    );
};

export default AssociatedConcepts;