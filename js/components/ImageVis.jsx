import React, {useRef, useState, useEffect} from 'react'
import { useModelState } from "@anywidget/react";

import * as d3 from 'd3';

const ImageVis = ({image=[]}) => {
  
	const ref = useRef("showImage");

	// const [image, setImage] = useModelState("visual_image");

	function flatten(myList) {

    let flattened = [];

    for (let i = 0; i < myList.length; i++) {
        for (let j = 0; j < myList[0].length; j++) {
            flattened.push({"x":j, "y":i, "value":myList[i][j]});
        }
    }

    return flattened

	}
	
	useEffect(() => {

		// console.log(image);

		let svg = d3.select(ref.current);

		if (image.length <= 0) {
			return
		}

		let flattened = flatten(image);
		
		svg.attr("width", Math.floor(image[0].length))
			.attr("height", Math.floor(image.length));

		svg.selectAll(".pixel")
			.data(flattened)
			.join("rect")
			.attr("class", "pixel")
			.attr("x", d => Math.floor(d.x))
			.attr("y", d => Math.floor(d.y))
			.attr("width", 1)
			.attr("height", 1)
			.attr("fill", d => `rgb(${d.value[2]}, ${d.value[1]}, ${d.value[0]})`)


	}, [image])    

  return (
    <div>
      <svg ref={ref} />
    </div>
  )
}

export default ImageVis;