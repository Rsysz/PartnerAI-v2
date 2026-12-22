// An asset-free articulated rig for the offline demo and headless runtime tests.
export const fixture = {
  skeleton: {spine: '4.3.13'},
  bones: [
    {name:'root'}, {name:'body',parent:'root'},
    {name:'head',parent:'body',y:36},
    {name:'elbow',parent:'body',x:37,y:2},
    {name:'palm',parent:'elbow',x:18,y:33},
  ],
  animations: {
    idle: {bones:{body:{translate:[{}, {time:1.2,y:5}, {time:2.4}]}}},
    wave: {bones:{elbow:{rotate:[{}, {time:.2,value:34}, {time:.45,value:-20},
      {time:.7,value:34}, {time:1,value:-20}, {time:1.25}]}}},
    nod: {bones:{head:{rotate:[{}, {time:.35,value:-18}, {time:.7}]}}},
    bow: {bones:{body:{rotate:[{}, {time:.4,value:25}, {time:1}]}}},
  },
};
