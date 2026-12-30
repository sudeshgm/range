(function(){let e=document.createElement(`link`).relList;if(e&&e.supports&&e.supports(`modulepreload`))return;for(let e of document.querySelectorAll(`link[rel="modulepreload"]`))n(e);new MutationObserver(e=>{for(let t of e)if(t.type===`childList`)for(let e of t.addedNodes)e.tagName===`LINK`&&e.rel===`modulepreload`&&n(e)}).observe(document,{childList:!0,subtree:!0});function t(e){let t={};return e.integrity&&(t.integrity=e.integrity),e.referrerPolicy&&(t.referrerPolicy=e.referrerPolicy),t.credentials=e.crossOrigin===`use-credentials`?`include`:e.crossOrigin===`anonymous`?`omit`:`same-origin`,t}function n(e){if(e.ep)return;e.ep=!0;let n=t(e);fetch(e.href,n)}})();var e=`attached`,t=1e3,n=1001,r=1002,i=1003,a=1004,o=1005,s=1006,c=1007,l=1008,u=1009,d=1010,f=1011,p=1012,m=1013,h=1014,g=1015,_=1016,v=1017,y=1018,b=1020,x=35902,S=35899,C=1021,w=1022,T=1023,E=1026,D=1027,O=1028,k=1029,A=1030,ee=1031,te=1033,ne=33776,j=33777,re=33778,M=33779,ie=35840,ae=35841,oe=35842,se=35843,ce=36196,le=37492,ue=37496,N=37488,de=37489,fe=37490,pe=37491,me=37808,he=37809,ge=37810,_e=37811,ve=37812,ye=37813,be=37814,xe=37815,Se=37816,Ce=37817,we=37818,Te=37819,Ee=37820,De=37821,Oe=36492,ke=36494,Ae=36495,je=36283,Me=36284,Ne=36285,Pe=36286,Fe=2300,P=2301,Ie=2302,Le=2303,Re=2400,F=2401,ze=2402,I=2500,Be=3200,Ve=3201,He=`srgb`,Ue=`srgb-linear`,We=`linear`,Ge=`srgb`,Ke=7680,qe=35044,Je=35048,Ye=2e3;function Xe(e){for(let t=e.length-1;t>=0;--t)if(e[t]>=65535)return!0;return!1}function Ze(e){return ArrayBuffer.isView(e)&&!(e instanceof DataView)}function Qe(e){return document.createElementNS(`http://www.w3.org/1999/xhtml`,e)}function $e(){let e=Qe(`canvas`);return e.style.display=`block`,e}var et={};function tt(...e){let t=`THREE.`+e.shift();console.log(t,...e)}function nt(e){let t=e[0];if(typeof t==`string`&&t.startsWith(`TSL:`)){let t=e[1];t&&t.isStackTrace?e[0]+=` `+t.getLocation():e[1]=`Stack trace not available. Enable "THREE.Node.captureStackTrace" to capture stack traces.`}return e}function L(...e){e=nt(e);let t=`THREE.`+e.shift();{let n=e[0];n&&n.isStackTrace?console.warn(n.getError(t)):console.warn(t,...e)}}function R(...e){e=nt(e);let t=`THREE.`+e.shift();{let n=e[0];n&&n.isStackTrace?console.error(n.getError(t)):console.error(t,...e)}}function rt(...e){let t=e.join(` `);t in et||(et[t]=!0,L(...e))}function it(e,t,n){return new Promise(function(r,i){function a(){switch(e.clientWaitSync(t,e.SYNC_FLUSH_COMMANDS_BIT,0)){case e.WAIT_FAILED:i();break;case e.TIMEOUT_EXPIRED:setTimeout(a,n);break;default:r()}}setTimeout(a,n)})}var at={0:0,2:6,4:4,3:5,1:1,6:2,7:7,5:3},ot=class{addEventListener(e,t){this._listeners===void 0&&(this._listeners={});let n=this._listeners;n[e]===void 0&&(n[e]=[]),n[e].indexOf(t)===-1&&n[e].push(t)}hasEventListener(e,t){let n=this._listeners;return n!==void 0&&n[e]!==void 0&&n[e].indexOf(t)!==-1}removeEventListener(e,t){let n=this._listeners;if(n===void 0)return;let r=n[e];if(r!==void 0){let e=r.indexOf(t);e!==-1&&r.splice(e,1)}}dispatchEvent(e){let t=this._listeners;if(t===void 0)return;let n=t[e.type];if(n!==void 0){e.target=this;let t=n.slice(0);for(let n=0,r=t.length;n<r;n++)t[n].call(this,e);e.target=null}}},st=`00.01.02.03.04.05.06.07.08.09.0a.0b.0c.0d.0e.0f.10.11.12.13.14.15.16.17.18.19.1a.1b.1c.1d.1e.1f.20.21.22.23.24.25.26.27.28.29.2a.2b.2c.2d.2e.2f.30.31.32.33.34.35.36.37.38.39.3a.3b.3c.3d.3e.3f.40.41.42.43.44.45.46.47.48.49.4a.4b.4c.4d.4e.4f.50.51.52.53.54.55.56.57.58.59.5a.5b.5c.5d.5e.5f.60.61.62.63.64.65.66.67.68.69.6a.6b.6c.6d.6e.6f.70.71.72.73.74.75.76.77.78.79.7a.7b.7c.7d.7e.7f.80.81.82.83.84.85.86.87.88.89.8a.8b.8c.8d.8e.8f.90.91.92.93.94.95.96.97.98.99.9a.9b.9c.9d.9e.9f.a0.a1.a2.a3.a4.a5.a6.a7.a8.a9.aa.ab.ac.ad.ae.af.b0.b1.b2.b3.b4.b5.b6.b7.b8.b9.ba.bb.bc.bd.be.bf.c0.c1.c2.c3.c4.c5.c6.c7.c8.c9.ca.cb.cc.cd.ce.cf.d0.d1.d2.d3.d4.d5.d6.d7.d8.d9.da.db.dc.dd.de.df.e0.e1.e2.e3.e4.e5.e6.e7.e8.e9.ea.eb.ec.ed.ee.ef.f0.f1.f2.f3.f4.f5.f6.f7.f8.f9.fa.fb.fc.fd.fe.ff`.split(`.`),ct=1234567,lt=Math.PI/180,ut=180/Math.PI;function dt(){let e=Math.random()*4294967295|0,t=Math.random()*4294967295|0,n=Math.random()*4294967295|0,r=Math.random()*4294967295|0;return(st[e&255]+st[e>>8&255]+st[e>>16&255]+st[e>>24&255]+`-`+st[t&255]+st[t>>8&255]+`-`+st[t>>16&15|64]+st[t>>24&255]+`-`+st[n&63|128]+st[n>>8&255]+`-`+st[n>>16&255]+st[n>>24&255]+st[r&255]+st[r>>8&255]+st[r>>16&255]+st[r>>24&255]).toLowerCase()}function z(e,t,n){return Math.max(t,Math.min(n,e))}function ft(e,t){return(e%t+t)%t}function pt(e,t,n,r,i){return r+(e-t)*(i-r)/(n-t)}function mt(e,t,n){return e===t?0:(n-e)/(t-e)}function ht(e,t,n){return(1-n)*e+n*t}function gt(e,t,n,r){return ht(e,t,1-Math.exp(-n*r))}function _t(e,t=1){return t-Math.abs(ft(e,t*2)-t)}function vt(e,t,n){return e<=t?0:e>=n?1:(e=(e-t)/(n-t),e*e*(3-2*e))}function yt(e,t,n){return e<=t?0:e>=n?1:(e=(e-t)/(n-t),e*e*e*(e*(e*6-15)+10))}function bt(e,t){return e+Math.floor(Math.random()*(t-e+1))}function xt(e,t){return e+Math.random()*(t-e)}function St(e){return e*(.5-Math.random())}function Ct(e){e!==void 0&&(ct=e);let t=ct+=1831565813;return t=Math.imul(t^t>>>15,t|1),t^=t+Math.imul(t^t>>>7,t|61),((t^t>>>14)>>>0)/4294967296}function wt(e){return e*lt}function Tt(e){return e*ut}function Et(e){return e>0&&Number.isInteger(e)&&2**Math.round(Math.log2(e))===e}function Dt(e){return 2**Math.ceil(Math.log(e)/Math.LN2)}function Ot(e){return 2**Math.floor(Math.log(e)/Math.LN2)}function kt(e,t,n,r,i){let a=Math.cos,o=Math.sin,s=a(n/2),c=o(n/2),l=a((t+r)/2),u=o((t+r)/2),d=a((t-r)/2),f=o((t-r)/2),p=a((r-t)/2),m=o((r-t)/2);switch(i){case`XYX`:e.set(s*u,c*d,c*f,s*l);break;case`YZY`:e.set(c*f,s*u,c*d,s*l);break;case`ZXZ`:e.set(c*d,c*f,s*u,s*l);break;case`XZX`:e.set(s*u,c*m,c*p,s*l);break;case`YXY`:e.set(c*p,s*u,c*m,s*l);break;case`ZYZ`:e.set(c*m,c*p,s*u,s*l);break;default:L(`MathUtils: .setQuaternionFromProperEuler() encountered an unknown order: `+i)}}function At(e){switch(e.constructor){case Uint32Array:return 4294967295;case Uint16Array:return 65535;case Uint8Array:case Uint8ClampedArray:return 255;case Int32Array:return 2147483647;case Int16Array:return 32767;case Int8Array:return 127;default:return}}function jt(e,t){if(t.constructor===Float32Array)return e;let n=At(t);if(n===void 0)throw Error(`THREE.MathUtils: Invalid component type.`);return Math.max(e/n,-1)}function Mt(e,t){if(t.constructor===Float32Array)return e;let n=At(t);if(n===void 0)throw Error(`THREE.MathUtils: Invalid component type.`);return Math.round(e*n)}var Nt={DEG2RAD:lt,RAD2DEG:ut,generateUUID:dt,clamp:z,euclideanModulo:ft,mapLinear:pt,inverseLerp:mt,lerp:ht,damp:gt,pingpong:_t,smoothstep:vt,smootherstep:yt,randInt:bt,randFloat:xt,randFloatSpread:St,seededRandom:Ct,degToRad:wt,radToDeg:Tt,isPowerOfTwo:Et,ceilPowerOfTwo:Dt,floorPowerOfTwo:Ot,setQuaternionFromProperEuler:kt,normalize:Mt,denormalize:jt},B=class{static{this.prototype.isVector2=!0}constructor(e=0,t=0){this.x=e,this.y=t}get width(){return this.x}set width(e){this.x=e}get height(){return this.y}set height(e){this.y=e}set(e,t){return this.x=e,this.y=t,this}setScalar(e){return this.x=e,this.y=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setComponent(e,t){switch(e){case 0:this.x=t;break;case 1:this.y=t;break;default:throw Error(`THREE.Vector2: index is out of range: `+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;default:throw Error(`THREE.Vector2: index is out of range: `+e)}}clone(){return new this.constructor(this.x,this.y)}copy(e){return this.x=e.x,this.y=e.y,this}add(e){return this.x+=e.x,this.y+=e.y,this}addScalar(e){return this.x+=e,this.y+=e,this}addVectors(e,t){return this.x=e.x+t.x,this.y=e.y+t.y,this}addScaledVector(e,t){return this.x+=e.x*t,this.y+=e.y*t,this}sub(e){return this.x-=e.x,this.y-=e.y,this}subScalar(e){return this.x-=e,this.y-=e,this}subVectors(e,t){return this.x=e.x-t.x,this.y=e.y-t.y,this}multiply(e){return this.x*=e.x,this.y*=e.y,this}multiplyScalar(e){return this.x*=e,this.y*=e,this}divide(e){return this.x/=e.x,this.y/=e.y,this}divideScalar(e){return this.multiplyScalar(1/e)}applyMatrix3(e){let t=this.x,n=this.y,r=e.elements;return this.x=r[0]*t+r[3]*n+r[6],this.y=r[1]*t+r[4]*n+r[7],this}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this}clamp(e,t){return this.x=z(this.x,e.x,t.x),this.y=z(this.y,e.y,t.y),this}clampScalar(e,t){return this.x=z(this.x,e,t),this.y=z(this.y,e,t),this}clampLength(e,t){let n=this.length();return this.divideScalar(n||1).multiplyScalar(z(n,e,t))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this}negate(){return this.x=-this.x,this.y=-this.y,this}dot(e){return this.x*e.x+this.y*e.y}cross(e){return this.x*e.y-this.y*e.x}lengthSq(){return this.x*this.x+this.y*this.y}length(){return Math.sqrt(this.x*this.x+this.y*this.y)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)}normalize(){return this.divideScalar(this.length()||1)}angle(){return Math.atan2(-this.y,-this.x)+Math.PI}angleTo(e){let t=Math.sqrt(this.lengthSq()*e.lengthSq());if(t===0)return Math.PI/2;let n=this.dot(e)/t;return Math.acos(z(n,-1,1))}distanceTo(e){return Math.sqrt(this.distanceToSquared(e))}distanceToSquared(e){let t=this.x-e.x,n=this.y-e.y;return t*t+n*n}manhattanDistanceTo(e){return Math.abs(this.x-e.x)+Math.abs(this.y-e.y)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,t){return this.x+=(e.x-this.x)*t,this.y+=(e.y-this.y)*t,this}lerpVectors(e,t,n){return this.x=e.x+(t.x-e.x)*n,this.y=e.y+(t.y-e.y)*n,this}equals(e){return e.x===this.x&&e.y===this.y}fromArray(e,t=0){return this.x=e[t],this.y=e[t+1],this}toArray(e=[],t=0){return e[t]=this.x,e[t+1]=this.y,e}fromBufferAttribute(e,t){return this.x=e.getX(t),this.y=e.getY(t),this}rotateAround(e,t){let n=Math.cos(t),r=Math.sin(t),i=this.x-e.x,a=this.y-e.y;return this.x=i*n-a*r+e.x,this.y=i*r+a*n+e.y,this}random(){return this.x=Math.random(),this.y=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y}},Pt=class{constructor(e=0,t=0,n=0,r=1){this.isQuaternion=!0,this._x=e,this._y=t,this._z=n,this._w=r}static slerpFlat(e,t,n,r,i,a,o){let s=n[r+0],c=n[r+1],l=n[r+2],u=n[r+3],d=i[a+0],f=i[a+1],p=i[a+2],m=i[a+3];if(u!==m||s!==d||c!==f||l!==p){let e=s*d+c*f+l*p+u*m;e<0&&(d=-d,f=-f,p=-p,m=-m,e=-e);let t=1-o;if(e<.9995){let n=Math.acos(e),r=Math.sin(n);t=Math.sin(t*n)/r,o=Math.sin(o*n)/r,s=s*t+d*o,c=c*t+f*o,l=l*t+p*o,u=u*t+m*o}else{s=s*t+d*o,c=c*t+f*o,l=l*t+p*o,u=u*t+m*o;let e=1/Math.sqrt(s*s+c*c+l*l+u*u);s*=e,c*=e,l*=e,u*=e}}e[t]=s,e[t+1]=c,e[t+2]=l,e[t+3]=u}static multiplyQuaternionsFlat(e,t,n,r,i,a){let o=n[r],s=n[r+1],c=n[r+2],l=n[r+3],u=i[a],d=i[a+1],f=i[a+2],p=i[a+3];return e[t]=o*p+l*u+s*f-c*d,e[t+1]=s*p+l*d+c*u-o*f,e[t+2]=c*p+l*f+o*d-s*u,e[t+3]=l*p-o*u-s*d-c*f,e}get x(){return this._x}set x(e){this._x=e,this._onChangeCallback()}get y(){return this._y}set y(e){this._y=e,this._onChangeCallback()}get z(){return this._z}set z(e){this._z=e,this._onChangeCallback()}get w(){return this._w}set w(e){this._w=e,this._onChangeCallback()}set(e,t,n,r){return this._x=e,this._y=t,this._z=n,this._w=r,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._w)}copy(e){return this._x=e.x,this._y=e.y,this._z=e.z,this._w=e.w,this._onChangeCallback(),this}setFromEuler(e,t=!0){let n=e._x,r=e._y,i=e._z,a=e._order,o=Math.cos,s=Math.sin,c=o(n/2),l=o(r/2),u=o(i/2),d=s(n/2),f=s(r/2),p=s(i/2);switch(a){case`XYZ`:this._x=d*l*u+c*f*p,this._y=c*f*u-d*l*p,this._z=c*l*p+d*f*u,this._w=c*l*u-d*f*p;break;case`YXZ`:this._x=d*l*u+c*f*p,this._y=c*f*u-d*l*p,this._z=c*l*p-d*f*u,this._w=c*l*u+d*f*p;break;case`ZXY`:this._x=d*l*u-c*f*p,this._y=c*f*u+d*l*p,this._z=c*l*p+d*f*u,this._w=c*l*u-d*f*p;break;case`ZYX`:this._x=d*l*u-c*f*p,this._y=c*f*u+d*l*p,this._z=c*l*p-d*f*u,this._w=c*l*u+d*f*p;break;case`YZX`:this._x=d*l*u+c*f*p,this._y=c*f*u+d*l*p,this._z=c*l*p-d*f*u,this._w=c*l*u-d*f*p;break;case`XZY`:this._x=d*l*u-c*f*p,this._y=c*f*u-d*l*p,this._z=c*l*p+d*f*u,this._w=c*l*u+d*f*p;break;default:L(`Quaternion: .setFromEuler() encountered an unknown order: `+a)}return t===!0&&this._onChangeCallback(),this}setFromAxisAngle(e,t){let n=t/2,r=Math.sin(n);return this._x=e.x*r,this._y=e.y*r,this._z=e.z*r,this._w=Math.cos(n),this._onChangeCallback(),this}setFromRotationMatrix(e){let t=e.elements,n=t[0],r=t[4],i=t[8],a=t[1],o=t[5],s=t[9],c=t[2],l=t[6],u=t[10],d=n+o+u;if(d>0){let e=.5/Math.sqrt(d+1);this._w=.25/e,this._x=(l-s)*e,this._y=(i-c)*e,this._z=(a-r)*e}else if(n>o&&n>u){let e=2*Math.sqrt(1+n-o-u);this._w=(l-s)/e,this._x=.25*e,this._y=(r+a)/e,this._z=(i+c)/e}else if(o>u){let e=2*Math.sqrt(1+o-n-u);this._w=(i-c)/e,this._x=(r+a)/e,this._y=.25*e,this._z=(s+l)/e}else{let e=2*Math.sqrt(1+u-n-o);this._w=(a-r)/e,this._x=(i+c)/e,this._y=(s+l)/e,this._z=.25*e}return this._onChangeCallback(),this}setFromUnitVectors(e,t){let n=e.dot(t)+1;return n<1e-8?(n=0,Math.abs(e.x)>Math.abs(e.z)?(this._x=-e.y,this._y=e.x,this._z=0,this._w=n):(this._x=0,this._y=-e.z,this._z=e.y,this._w=n)):(this._x=e.y*t.z-e.z*t.y,this._y=e.z*t.x-e.x*t.z,this._z=e.x*t.y-e.y*t.x,this._w=n),this.normalize()}angleTo(e){return 2*Math.acos(Math.abs(z(this.dot(e),-1,1)))}rotateTowards(e,t){let n=this.angleTo(e);if(n===0)return this;let r=Math.min(1,t/n);return this.slerp(e,r),this}identity(){return this.set(0,0,0,1)}invert(){return this.conjugate()}conjugate(){return this._x*=-1,this._y*=-1,this._z*=-1,this._onChangeCallback(),this}dot(e){return this._x*e._x+this._y*e._y+this._z*e._z+this._w*e._w}lengthSq(){return this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w}length(){return Math.sqrt(this._x*this._x+this._y*this._y+this._z*this._z+this._w*this._w)}normalize(){let e=this.length();return e===0?(this._x=0,this._y=0,this._z=0,this._w=1):(e=1/e,this._x*=e,this._y*=e,this._z*=e,this._w*=e),this._onChangeCallback(),this}multiply(e){return this.multiplyQuaternions(this,e)}premultiply(e){return this.multiplyQuaternions(e,this)}multiplyQuaternions(e,t){let n=e._x,r=e._y,i=e._z,a=e._w,o=t._x,s=t._y,c=t._z,l=t._w;return this._x=n*l+a*o+r*c-i*s,this._y=r*l+a*s+i*o-n*c,this._z=i*l+a*c+n*s-r*o,this._w=a*l-n*o-r*s-i*c,this._onChangeCallback(),this}slerp(e,t){let n=e._x,r=e._y,i=e._z,a=e._w,o=this.dot(e);o<0&&(n=-n,r=-r,i=-i,a=-a,o=-o);let s=1-t;if(o<.9995){let e=Math.acos(o),c=Math.sin(e);s=Math.sin(s*e)/c,t=Math.sin(t*e)/c,this._x=this._x*s+n*t,this._y=this._y*s+r*t,this._z=this._z*s+i*t,this._w=this._w*s+a*t,this._onChangeCallback()}else this._x=this._x*s+n*t,this._y=this._y*s+r*t,this._z=this._z*s+i*t,this._w=this._w*s+a*t,this.normalize();return this}slerpQuaternions(e,t,n){return this.copy(e).slerp(t,n)}random(){let e=2*Math.PI*Math.random(),t=2*Math.PI*Math.random(),n=Math.random(),r=Math.sqrt(1-n),i=Math.sqrt(n);return this.set(r*Math.sin(e),r*Math.cos(e),i*Math.sin(t),i*Math.cos(t))}equals(e){return e._x===this._x&&e._y===this._y&&e._z===this._z&&e._w===this._w}fromArray(e,t=0){return this._x=e[t],this._y=e[t+1],this._z=e[t+2],this._w=e[t+3],this._onChangeCallback(),this}toArray(e=[],t=0){return e[t]=this._x,e[t+1]=this._y,e[t+2]=this._z,e[t+3]=this._w,e}fromBufferAttribute(e,t){return this._x=e.getX(t),this._y=e.getY(t),this._z=e.getZ(t),this._w=e.getW(t),this._onChangeCallback(),this}toJSON(){return this.toArray()}_onChange(e){return this._onChangeCallback=e,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._w}},V=class{static{this.prototype.isVector3=!0}constructor(e=0,t=0,n=0){this.x=e,this.y=t,this.z=n}set(e,t,n){return n===void 0&&(n=this.z),this.x=e,this.y=t,this.z=n,this}setScalar(e){return this.x=e,this.y=e,this.z=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setZ(e){return this.z=e,this}setComponent(e,t){switch(e){case 0:this.x=t;break;case 1:this.y=t;break;case 2:this.z=t;break;default:throw Error(`THREE.Vector3: index is out of range: `+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;case 2:return this.z;default:throw Error(`THREE.Vector3: index is out of range: `+e)}}clone(){return new this.constructor(this.x,this.y,this.z)}copy(e){return this.x=e.x,this.y=e.y,this.z=e.z,this}add(e){return this.x+=e.x,this.y+=e.y,this.z+=e.z,this}addScalar(e){return this.x+=e,this.y+=e,this.z+=e,this}addVectors(e,t){return this.x=e.x+t.x,this.y=e.y+t.y,this.z=e.z+t.z,this}addScaledVector(e,t){return this.x+=e.x*t,this.y+=e.y*t,this.z+=e.z*t,this}sub(e){return this.x-=e.x,this.y-=e.y,this.z-=e.z,this}subScalar(e){return this.x-=e,this.y-=e,this.z-=e,this}subVectors(e,t){return this.x=e.x-t.x,this.y=e.y-t.y,this.z=e.z-t.z,this}multiply(e){return this.x*=e.x,this.y*=e.y,this.z*=e.z,this}multiplyScalar(e){return this.x*=e,this.y*=e,this.z*=e,this}multiplyVectors(e,t){return this.x=e.x*t.x,this.y=e.y*t.y,this.z=e.z*t.z,this}applyEuler(e){return this.applyQuaternion(It.setFromEuler(e))}applyAxisAngle(e,t){return this.applyQuaternion(It.setFromAxisAngle(e,t))}applyMatrix3(e){let t=this.x,n=this.y,r=this.z,i=e.elements;return this.x=i[0]*t+i[3]*n+i[6]*r,this.y=i[1]*t+i[4]*n+i[7]*r,this.z=i[2]*t+i[5]*n+i[8]*r,this}applyNormalMatrix(e){return this.applyMatrix3(e).normalize()}applyMatrix4(e){let t=this.x,n=this.y,r=this.z,i=e.elements,a=1/(i[3]*t+i[7]*n+i[11]*r+i[15]);return this.x=(i[0]*t+i[4]*n+i[8]*r+i[12])*a,this.y=(i[1]*t+i[5]*n+i[9]*r+i[13])*a,this.z=(i[2]*t+i[6]*n+i[10]*r+i[14])*a,this}applyQuaternion(e){let t=this.x,n=this.y,r=this.z,i=e.x,a=e.y,o=e.z,s=e.w,c=2*(a*r-o*n),l=2*(o*t-i*r),u=2*(i*n-a*t);return this.x=t+s*c+a*u-o*l,this.y=n+s*l+o*c-i*u,this.z=r+s*u+i*l-a*c,this}project(e){return this.applyMatrix4(e.matrixWorldInverse).applyMatrix4(e.projectionMatrix)}unproject(e){return this.applyMatrix4(e.projectionMatrixInverse).applyMatrix4(e.matrixWorld)}transformDirection(e){let t=this.x,n=this.y,r=this.z,i=e.elements;return this.x=i[0]*t+i[4]*n+i[8]*r,this.y=i[1]*t+i[5]*n+i[9]*r,this.z=i[2]*t+i[6]*n+i[10]*r,this.normalize()}divide(e){return this.x/=e.x,this.y/=e.y,this.z/=e.z,this}divideScalar(e){return this.multiplyScalar(1/e)}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this.z=Math.min(this.z,e.z),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this.z=Math.max(this.z,e.z),this}clamp(e,t){return this.x=z(this.x,e.x,t.x),this.y=z(this.y,e.y,t.y),this.z=z(this.z,e.z,t.z),this}clampScalar(e,t){return this.x=z(this.x,e,t),this.y=z(this.y,e,t),this.z=z(this.z,e,t),this}clampLength(e,t){let n=this.length();return this.divideScalar(n||1).multiplyScalar(z(n,e,t))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this}dot(e){return this.x*e.x+this.y*e.y+this.z*e.z}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)}normalize(){return this.divideScalar(this.length()||1)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,t){return this.x+=(e.x-this.x)*t,this.y+=(e.y-this.y)*t,this.z+=(e.z-this.z)*t,this}lerpVectors(e,t,n){return this.x=e.x+(t.x-e.x)*n,this.y=e.y+(t.y-e.y)*n,this.z=e.z+(t.z-e.z)*n,this}cross(e){return this.crossVectors(this,e)}crossVectors(e,t){let n=e.x,r=e.y,i=e.z,a=t.x,o=t.y,s=t.z;return this.x=r*s-i*o,this.y=i*a-n*s,this.z=n*o-r*a,this}projectOnVector(e){let t=e.lengthSq();if(t===0)return this.set(0,0,0);let n=e.dot(this)/t;return this.copy(e).multiplyScalar(n)}projectOnPlane(e){return Ft.copy(this).projectOnVector(e),this.sub(Ft)}reflect(e){return this.sub(Ft.copy(e).multiplyScalar(2*this.dot(e)))}angleTo(e){let t=Math.sqrt(this.lengthSq()*e.lengthSq());if(t===0)return Math.PI/2;let n=this.dot(e)/t;return Math.acos(z(n,-1,1))}distanceTo(e){return Math.sqrt(this.distanceToSquared(e))}distanceToSquared(e){let t=this.x-e.x,n=this.y-e.y,r=this.z-e.z;return t*t+n*n+r*r}manhattanDistanceTo(e){return Math.abs(this.x-e.x)+Math.abs(this.y-e.y)+Math.abs(this.z-e.z)}setFromSpherical(e){return this.setFromSphericalCoords(e.radius,e.phi,e.theta)}setFromSphericalCoords(e,t,n){let r=Math.sin(t)*e;return this.x=r*Math.sin(n),this.y=Math.cos(t)*e,this.z=r*Math.cos(n),this}setFromCylindrical(e){return this.setFromCylindricalCoords(e.radius,e.theta,e.y)}setFromCylindricalCoords(e,t,n){return this.x=e*Math.sin(t),this.y=n,this.z=e*Math.cos(t),this}setFromMatrixPosition(e){let t=e.elements;return this.x=t[12],this.y=t[13],this.z=t[14],this}setFromMatrixScale(e){let t=this.setFromMatrixColumn(e,0).length(),n=this.setFromMatrixColumn(e,1).length(),r=this.setFromMatrixColumn(e,2).length();return this.x=t,this.y=n,this.z=r,this}setFromMatrixColumn(e,t){return this.fromArray(e.elements,t*4)}setFromMatrix3Column(e,t){return this.fromArray(e.elements,t*3)}setFromEuler(e){return this.x=e._x,this.y=e._y,this.z=e._z,this}setFromColor(e){return this.x=e.r,this.y=e.g,this.z=e.b,this}equals(e){return e.x===this.x&&e.y===this.y&&e.z===this.z}fromArray(e,t=0){return this.x=e[t],this.y=e[t+1],this.z=e[t+2],this}toArray(e=[],t=0){return e[t]=this.x,e[t+1]=this.y,e[t+2]=this.z,e}fromBufferAttribute(e,t){return this.x=e.getX(t),this.y=e.getY(t),this.z=e.getZ(t),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this}randomDirection(){let e=Math.random()*Math.PI*2,t=Math.random()*2-1,n=Math.sqrt(1-t*t);return this.x=n*Math.cos(e),this.y=t,this.z=n*Math.sin(e),this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z}},Ft=new V,It=new Pt,Lt=class{static{this.prototype.isMatrix3=!0}constructor(e,t,n,r,i,a,o,s,c){this.elements=[1,0,0,0,1,0,0,0,1],e!==void 0&&this.set(e,t,n,r,i,a,o,s,c)}set(e,t,n,r,i,a,o,s,c){let l=this.elements;return l[0]=e,l[1]=r,l[2]=o,l[3]=t,l[4]=i,l[5]=s,l[6]=n,l[7]=a,l[8]=c,this}identity(){return this.set(1,0,0,0,1,0,0,0,1),this}copy(e){let t=this.elements,n=e.elements;return t[0]=n[0],t[1]=n[1],t[2]=n[2],t[3]=n[3],t[4]=n[4],t[5]=n[5],t[6]=n[6],t[7]=n[7],t[8]=n[8],this}extractBasis(e,t,n){return e.setFromMatrix3Column(this,0),t.setFromMatrix3Column(this,1),n.setFromMatrix3Column(this,2),this}setFromMatrix4(e){let t=e.elements;return this.set(t[0],t[4],t[8],t[1],t[5],t[9],t[2],t[6],t[10]),this}multiply(e){return this.multiplyMatrices(this,e)}premultiply(e){return this.multiplyMatrices(e,this)}multiplyMatrices(e,t){let n=e.elements,r=t.elements,i=this.elements,a=n[0],o=n[3],s=n[6],c=n[1],l=n[4],u=n[7],d=n[2],f=n[5],p=n[8],m=r[0],h=r[3],g=r[6],_=r[1],v=r[4],y=r[7],b=r[2],x=r[5],S=r[8];return i[0]=a*m+o*_+s*b,i[3]=a*h+o*v+s*x,i[6]=a*g+o*y+s*S,i[1]=c*m+l*_+u*b,i[4]=c*h+l*v+u*x,i[7]=c*g+l*y+u*S,i[2]=d*m+f*_+p*b,i[5]=d*h+f*v+p*x,i[8]=d*g+f*y+p*S,this}multiplyScalar(e){let t=this.elements;return t[0]*=e,t[3]*=e,t[6]*=e,t[1]*=e,t[4]*=e,t[7]*=e,t[2]*=e,t[5]*=e,t[8]*=e,this}determinant(){let e=this.elements,t=e[0],n=e[1],r=e[2],i=e[3],a=e[4],o=e[5],s=e[6],c=e[7],l=e[8];return t*a*l-t*o*c-n*i*l+n*o*s+r*i*c-r*a*s}invert(){let e=this.elements,t=e[0],n=e[1],r=e[2],i=e[3],a=e[4],o=e[5],s=e[6],c=e[7],l=e[8],u=l*a-o*c,d=o*s-l*i,f=c*i-a*s,p=t*u+n*d+r*f;if(p===0)return this.set(0,0,0,0,0,0,0,0,0);let m=1/p;return e[0]=u*m,e[1]=(r*c-l*n)*m,e[2]=(o*n-r*a)*m,e[3]=d*m,e[4]=(l*t-r*s)*m,e[5]=(r*i-o*t)*m,e[6]=f*m,e[7]=(n*s-c*t)*m,e[8]=(a*t-n*i)*m,this}transpose(){let e,t=this.elements;return e=t[1],t[1]=t[3],t[3]=e,e=t[2],t[2]=t[6],t[6]=e,e=t[5],t[5]=t[7],t[7]=e,this}getNormalMatrix(e){return this.setFromMatrix4(e).invert().transpose()}transposeIntoArray(e){let t=this.elements;return e[0]=t[0],e[1]=t[3],e[2]=t[6],e[3]=t[1],e[4]=t[4],e[5]=t[7],e[6]=t[2],e[7]=t[5],e[8]=t[8],this}setUvTransform(e,t,n,r,i,a,o){let s=Math.cos(i),c=Math.sin(i);return this.set(n*s,n*c,-n*(s*a+c*o)+a+e,-r*c,r*s,-r*(-c*a+s*o)+o+t,0,0,1),this}scale(e,t){return rt(`Matrix3: .scale() is deprecated. Use .makeScale() instead.`),this.premultiply(Rt.makeScale(e,t)),this}rotate(e){return rt(`Matrix3: .rotate() is deprecated. Use .makeRotation() instead.`),this.premultiply(Rt.makeRotation(-e)),this}translate(e,t){return rt(`Matrix3: .translate() is deprecated. Use .makeTranslation() instead.`),this.premultiply(Rt.makeTranslation(e,t)),this}makeTranslation(e,t){return e.isVector2?this.set(1,0,e.x,0,1,e.y,0,0,1):this.set(1,0,e,0,1,t,0,0,1),this}makeRotation(e){let t=Math.cos(e),n=Math.sin(e);return this.set(t,-n,0,n,t,0,0,0,1),this}makeScale(e,t){return this.set(e,0,0,0,t,0,0,0,1),this}equals(e){let t=this.elements,n=e.elements;for(let e=0;e<9;e++)if(t[e]!==n[e])return!1;return!0}fromArray(e,t=0){for(let n=0;n<9;n++)this.elements[n]=e[n+t];return this}toArray(e=[],t=0){let n=this.elements;return e[t]=n[0],e[t+1]=n[1],e[t+2]=n[2],e[t+3]=n[3],e[t+4]=n[4],e[t+5]=n[5],e[t+6]=n[6],e[t+7]=n[7],e[t+8]=n[8],e}clone(){return new this.constructor().fromArray(this.elements)}},Rt=new Lt,zt=new Lt().set(.4123908,.3575843,.1804808,.212639,.7151687,.0721923,.0193308,.1191948,.9505322),Bt=new Lt().set(3.2409699,-1.5373832,-.4986108,-.9692436,1.8759675,.0415551,.0556301,-.203977,1.0569715);function Vt(){let e={enabled:!0,workingColorSpace:Ue,spaces:{},convert:function(e,t,n){return this.enabled===!1||t===n||!t||!n||(this.spaces[t].transfer===`srgb`&&(e.r=Ut(e.r),e.g=Ut(e.g),e.b=Ut(e.b)),this.spaces[t].primaries!==this.spaces[n].primaries&&(e.applyMatrix3(this.spaces[t].toXYZ),e.applyMatrix3(this.spaces[n].fromXYZ)),this.spaces[n].transfer===`srgb`&&(e.r=Wt(e.r),e.g=Wt(e.g),e.b=Wt(e.b))),e},workingToColorSpace:function(e,t){return this.convert(e,this.workingColorSpace,t)},colorSpaceToWorking:function(e,t){return this.convert(e,t,this.workingColorSpace)},getPrimaries:function(e){return this.spaces[e].primaries},getTransfer:function(e){return e===``?We:this.spaces[e].transfer},getToneMappingMode:function(e){return this.spaces[e].outputColorSpaceConfig.toneMappingMode||`standard`},getLuminanceCoefficients:function(e,t=this.workingColorSpace){return e.fromArray(this.spaces[t].luminanceCoefficients)},define:function(e){Object.assign(this.spaces,e)},_getMatrix:function(e,t,n){return e.copy(this.spaces[n].fromXYZ).multiply(this.spaces[t].toXYZ)},_getDrawingBufferColorSpace:function(e){return this.spaces[e].outputColorSpaceConfig.drawingBufferColorSpace},_getUnpackColorSpace:function(e=this.workingColorSpace){return this.spaces[e].workingColorSpaceConfig.unpackColorSpace}},t=[.64,.33,.3,.6,.15,.06],n=[.2126,.7152,.0722],r=[.3127,.329];return e.define({[Ue]:{primaries:t,whitePoint:r,transfer:We,toXYZ:zt,fromXYZ:Bt,luminanceCoefficients:n,workingColorSpaceConfig:{unpackColorSpace:He},outputColorSpaceConfig:{drawingBufferColorSpace:He}},[He]:{primaries:t,whitePoint:r,transfer:Ge,toXYZ:zt,fromXYZ:Bt,luminanceCoefficients:n,outputColorSpaceConfig:{drawingBufferColorSpace:He}}}),e}var Ht=Vt();function Ut(e){return e<.04045?e*.0773993808:(e*.9478672986+.0521327014)**2.4}function Wt(e){return e<.0031308?e*12.92:1.055*e**.41666-.055}var Gt,Kt=class{static getDataURL(e,t=`image/png`){if(/^data:/i.test(e.src)||typeof HTMLCanvasElement>`u`)return e.src;let n;if(e instanceof HTMLCanvasElement)n=e;else{Gt===void 0&&(Gt=Qe(`canvas`)),Gt.width=e.width,Gt.height=e.height;let t=Gt.getContext(`2d`);e instanceof ImageData?t.putImageData(e,0,0):t.drawImage(e,0,0,e.width,e.height),n=Gt}return n.toDataURL(t)}static sRGBToLinear(e){if(typeof HTMLImageElement<`u`&&e instanceof HTMLImageElement||typeof HTMLCanvasElement<`u`&&e instanceof HTMLCanvasElement||typeof ImageBitmap<`u`&&e instanceof ImageBitmap){let t=Qe(`canvas`);t.width=e.width,t.height=e.height;let n=t.getContext(`2d`);n.drawImage(e,0,0,e.width,e.height);let r=n.getImageData(0,0,e.width,e.height),i=r.data;for(let e=0;e<i.length;e++)i[e]=Ut(i[e]/255)*255;return n.putImageData(r,0,0),t}if(e.data){let t=e.data.slice(0);for(let e=0;e<t.length;e++)t instanceof Uint8Array||t instanceof Uint8ClampedArray?t[e]=Math.floor(Ut(t[e]/255)*255):t[e]=Ut(t[e]);return{data:t,width:e.width,height:e.height}}return L(`ImageUtils.sRGBToLinear(): Unsupported image type. No color space conversion applied.`),e}},qt=0,Jt=class{constructor(e=null){this.isTextureSource=!0,Object.defineProperty(this,"id",{value:qt++}),this.uuid=dt(),this.data=e,this.dataReady=!0,this.version=0}getSize(e){let t=this.data;return typeof HTMLVideoElement<`u`&&t instanceof HTMLVideoElement?e.set(t.videoWidth,t.videoHeight,0):typeof VideoFrame<`u`&&t instanceof VideoFrame?e.set(t.displayWidth,t.displayHeight,0):t===null?e.set(0,0,0):e.set(t.width||0,t.height||0,t.depth||0),e}set needsUpdate(e){e===!0&&this.version++}toJSON(e){let t=e===void 0||typeof e==`string`;if(!t&&e.images[this.uuid]!==void 0)return e.images[this.uuid];let n={uuid:this.uuid,url:``},r=this.data;if(r!==null){let e;if(Array.isArray(r)){e=[];for(let t=0,n=r.length;t<n;t++)r[t].isDataTexture?e.push(Yt(r[t].image)):e.push(Yt(r[t]))}else e=Yt(r);n.url=e}return t||(e.images[this.uuid]=n),n}};function Yt(e){return typeof HTMLImageElement<`u`&&e instanceof HTMLImageElement||typeof HTMLCanvasElement<`u`&&e instanceof HTMLCanvasElement||typeof ImageBitmap<`u`&&e instanceof ImageBitmap?Kt.getDataURL(e):e.data?{data:Array.from(e.data),width:e.width,height:e.height,type:e.data.constructor.name}:(L(`Texture: Unable to serialize Texture.`),{})}var Xt=0,Zt=new V,Qt=class e extends ot{constructor(t=e.DEFAULT_IMAGE,r=e.DEFAULT_MAPPING,i=n,a=n,o=s,c=l,d=T,f=u,p=e.DEFAULT_ANISOTROPY,m=``){super(),this.isTexture=!0,Object.defineProperty(this,"id",{value:Xt++}),this.uuid=dt(),this.name=``,this.source=new Jt(t),this.mipmaps=[],this.mapping=r,this.channel=0,this.wrapS=i,this.wrapT=a,this.magFilter=o,this.minFilter=c,this.anisotropy=p,this.format=d,this.internalFormat=null,this.type=f,this.offset=new B(0,0),this.repeat=new B(1,1),this.center=new B(0,0),this.rotation=0,this.matrixAutoUpdate=!0,this.matrix=new Lt,this.generateMipmaps=!0,this.mipmapsAutoUpdate=!0,this.premultiplyAlpha=!1,this.flipY=!0,this.unpackAlignment=4,this.colorSpace=m,this.userData={},this.updateRanges=[],this.version=0,this.onUpdate=null,this.renderTarget=null,this.isRenderTargetTexture=!1,this.isArrayTexture=!!(t&&t.depth&&t.depth>1),this.pmremVersion=0,this.isPMREMTexture=!1,this.normalized=!1}get width(){return this.source.getSize(Zt).x}get height(){return this.source.getSize(Zt).y}get depth(){return this.source.getSize(Zt).z}get image(){return this.source.data}set image(e){this.source.data=e}updateMatrix(){this.matrix.setUvTransform(this.offset.x,this.offset.y,this.repeat.x,this.repeat.y,this.rotation,this.center.x,this.center.y)}addUpdateRange(e,t){this.updateRanges.push({start:e,count:t})}clearUpdateRanges(){this.updateRanges.length=0}clone(){return new this.constructor().copy(this)}copy(e){return this.name=e.name,this.source=e.source,this.mipmaps=e.mipmaps.slice(0),this.mapping=e.mapping,this.channel=e.channel,this.wrapS=e.wrapS,this.wrapT=e.wrapT,this.magFilter=e.magFilter,this.minFilter=e.minFilter,this.anisotropy=e.anisotropy,this.format=e.format,this.internalFormat=e.internalFormat,this.type=e.type,this.normalized=e.normalized,this.offset.copy(e.offset),this.repeat.copy(e.repeat),this.center.copy(e.center),this.rotation=e.rotation,this.matrixAutoUpdate=e.matrixAutoUpdate,this.matrix.copy(e.matrix),this.generateMipmaps=e.generateMipmaps,this.mipmapsAutoUpdate=e.mipmapsAutoUpdate,this.premultiplyAlpha=e.premultiplyAlpha,this.flipY=e.flipY,this.unpackAlignment=e.unpackAlignment,this.colorSpace=e.colorSpace,this.renderTarget=e.renderTarget,this.isRenderTargetTexture=e.isRenderTargetTexture,this.isPMREMTexture=e.isPMREMTexture,this.isArrayTexture=e.isArrayTexture,this.userData=JSON.parse(JSON.stringify(e.userData)),this.needsUpdate=!0,this}setValues(e){for(let t in e){let n=e[t];if(n===void 0){L(`Texture.setValues(): parameter '${t}' has value of undefined.`);continue}let r=this[t];r===void 0?L(`Texture.setValues(): property '${t}' does not exist.`):r&&n&&r.isVector2&&n.isVector2||r&&n&&r.isVector3&&n.isVector3||r&&n&&r.isMatrix3&&n.isMatrix3?r.copy(n):this[t]=n}}toJSON(e){let t=e===void 0||typeof e==`string`;if(!t&&e.textures[this.uuid]!==void 0)return e.textures[this.uuid];let n={metadata:{version:4.7,type:`Texture`,generator:`Texture.toJSON`},uuid:this.uuid,name:this.name,image:this.source.toJSON(e).uuid,mapping:this.mapping,channel:this.channel,repeat:[this.repeat.x,this.repeat.y],offset:[this.offset.x,this.offset.y],center:[this.center.x,this.center.y],rotation:this.rotation,wrap:[this.wrapS,this.wrapT],format:this.format,internalFormat:this.internalFormat,type:this.type,normalized:this.normalized,colorSpace:this.colorSpace,minFilter:this.minFilter,magFilter:this.magFilter,anisotropy:this.anisotropy,flipY:this.flipY,generateMipmaps:this.generateMipmaps,mipmapsAutoUpdate:this.mipmapsAutoUpdate,premultiplyAlpha:this.premultiplyAlpha,unpackAlignment:this.unpackAlignment};return Object.keys(this.userData).length>0&&(n.userData=this.userData),t||(e.textures[this.uuid]=n),n}dispose(){this.dispatchEvent({type:`dispose`})}transformUv(e){if(this.mapping!==300)return e;if(e.applyMatrix3(this.matrix),e.x<0||e.x>1)switch(this.wrapS){case t:e.x-=Math.floor(e.x);break;case n:e.x=e.x<0?0:1;break;case r:Math.abs(Math.floor(e.x)%2)===1?e.x=Math.ceil(e.x)-e.x:e.x-=Math.floor(e.x)}if(e.y<0||e.y>1)switch(this.wrapT){case t:e.y-=Math.floor(e.y);break;case n:e.y=e.y<0?0:1;break;case r:Math.abs(Math.floor(e.y)%2)===1?e.y=Math.ceil(e.y)-e.y:e.y-=Math.floor(e.y)}return this.flipY&&(e.y=1-e.y),e}set needsUpdate(e){e===!0&&(this.version++,this.source.needsUpdate=!0)}set needsPMREMUpdate(e){e===!0&&this.pmremVersion++}};Qt.DEFAULT_IMAGE=null,Qt.DEFAULT_MAPPING=300,Qt.DEFAULT_ANISOTROPY=1;var $t=class{static{this.prototype.isVector4=!0}constructor(e=0,t=0,n=0,r=1){this.x=e,this.y=t,this.z=n,this.w=r}get width(){return this.z}set width(e){this.z=e}get height(){return this.w}set height(e){this.w=e}set(e,t,n,r){return this.x=e,this.y=t,this.z=n,this.w=r,this}setScalar(e){return this.x=e,this.y=e,this.z=e,this.w=e,this}setX(e){return this.x=e,this}setY(e){return this.y=e,this}setZ(e){return this.z=e,this}setW(e){return this.w=e,this}setComponent(e,t){switch(e){case 0:this.x=t;break;case 1:this.y=t;break;case 2:this.z=t;break;case 3:this.w=t;break;default:throw Error(`THREE.Vector4: index is out of range: `+e)}return this}getComponent(e){switch(e){case 0:return this.x;case 1:return this.y;case 2:return this.z;case 3:return this.w;default:throw Error(`THREE.Vector4: index is out of range: `+e)}}clone(){return new this.constructor(this.x,this.y,this.z,this.w)}copy(e){return this.x=e.x,this.y=e.y,this.z=e.z,this.w=e.w===void 0?1:e.w,this}add(e){return this.x+=e.x,this.y+=e.y,this.z+=e.z,this.w+=e.w,this}addScalar(e){return this.x+=e,this.y+=e,this.z+=e,this.w+=e,this}addVectors(e,t){return this.x=e.x+t.x,this.y=e.y+t.y,this.z=e.z+t.z,this.w=e.w+t.w,this}addScaledVector(e,t){return this.x+=e.x*t,this.y+=e.y*t,this.z+=e.z*t,this.w+=e.w*t,this}sub(e){return this.x-=e.x,this.y-=e.y,this.z-=e.z,this.w-=e.w,this}subScalar(e){return this.x-=e,this.y-=e,this.z-=e,this.w-=e,this}subVectors(e,t){return this.x=e.x-t.x,this.y=e.y-t.y,this.z=e.z-t.z,this.w=e.w-t.w,this}multiply(e){return this.x*=e.x,this.y*=e.y,this.z*=e.z,this.w*=e.w,this}multiplyScalar(e){return this.x*=e,this.y*=e,this.z*=e,this.w*=e,this}applyMatrix4(e){let t=this.x,n=this.y,r=this.z,i=this.w,a=e.elements;return this.x=a[0]*t+a[4]*n+a[8]*r+a[12]*i,this.y=a[1]*t+a[5]*n+a[9]*r+a[13]*i,this.z=a[2]*t+a[6]*n+a[10]*r+a[14]*i,this.w=a[3]*t+a[7]*n+a[11]*r+a[15]*i,this}divide(e){return this.x/=e.x,this.y/=e.y,this.z/=e.z,this.w/=e.w,this}divideScalar(e){return this.multiplyScalar(1/e)}setAxisAngleFromQuaternion(e){this.w=2*Math.acos(e.w);let t=Math.sqrt(1-e.w*e.w);return t<1e-4?(this.x=1,this.y=0,this.z=0):(this.x=e.x/t,this.y=e.y/t,this.z=e.z/t),this}setAxisAngleFromRotationMatrix(e){let t,n,r,i,a=.01,o=.1,s=e.elements,c=s[0],l=s[4],u=s[8],d=s[1],f=s[5],p=s[9],m=s[2],h=s[6],g=s[10];if(Math.abs(l-d)<a&&Math.abs(u-m)<a&&Math.abs(p-h)<a){if(Math.abs(l+d)<o&&Math.abs(u+m)<o&&Math.abs(p+h)<o&&Math.abs(c+f+g-3)<o)return this.set(1,0,0,0),this;t=Math.PI;let e=(c+1)/2,s=(f+1)/2,_=(g+1)/2,v=(l+d)/4,y=(u+m)/4,b=(p+h)/4;return e>s&&e>_?e<a?(n=0,r=.707106781,i=.707106781):(n=Math.sqrt(e),r=v/n,i=y/n):s>_?s<a?(n=.707106781,r=0,i=.707106781):(r=Math.sqrt(s),n=v/r,i=b/r):_<a?(n=.707106781,r=.707106781,i=0):(i=Math.sqrt(_),n=y/i,r=b/i),this.set(n,r,i,t),this}let _=Math.sqrt((h-p)*(h-p)+(u-m)*(u-m)+(d-l)*(d-l));return Math.abs(_)<.001&&(_=1),this.x=(h-p)/_,this.y=(u-m)/_,this.z=(d-l)/_,this.w=Math.acos((c+f+g-1)/2),this}setFromMatrixPosition(e){let t=e.elements;return this.x=t[12],this.y=t[13],this.z=t[14],this.w=t[15],this}min(e){return this.x=Math.min(this.x,e.x),this.y=Math.min(this.y,e.y),this.z=Math.min(this.z,e.z),this.w=Math.min(this.w,e.w),this}max(e){return this.x=Math.max(this.x,e.x),this.y=Math.max(this.y,e.y),this.z=Math.max(this.z,e.z),this.w=Math.max(this.w,e.w),this}clamp(e,t){return this.x=z(this.x,e.x,t.x),this.y=z(this.y,e.y,t.y),this.z=z(this.z,e.z,t.z),this.w=z(this.w,e.w,t.w),this}clampScalar(e,t){return this.x=z(this.x,e,t),this.y=z(this.y,e,t),this.z=z(this.z,e,t),this.w=z(this.w,e,t),this}clampLength(e,t){let n=this.length();return this.divideScalar(n||1).multiplyScalar(z(n,e,t))}floor(){return this.x=Math.floor(this.x),this.y=Math.floor(this.y),this.z=Math.floor(this.z),this.w=Math.floor(this.w),this}ceil(){return this.x=Math.ceil(this.x),this.y=Math.ceil(this.y),this.z=Math.ceil(this.z),this.w=Math.ceil(this.w),this}round(){return this.x=Math.round(this.x),this.y=Math.round(this.y),this.z=Math.round(this.z),this.w=Math.round(this.w),this}roundToZero(){return this.x=Math.trunc(this.x),this.y=Math.trunc(this.y),this.z=Math.trunc(this.z),this.w=Math.trunc(this.w),this}negate(){return this.x=-this.x,this.y=-this.y,this.z=-this.z,this.w=-this.w,this}dot(e){return this.x*e.x+this.y*e.y+this.z*e.z+this.w*e.w}lengthSq(){return this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w}length(){return Math.sqrt(this.x*this.x+this.y*this.y+this.z*this.z+this.w*this.w)}manhattanLength(){return Math.abs(this.x)+Math.abs(this.y)+Math.abs(this.z)+Math.abs(this.w)}normalize(){return this.divideScalar(this.length()||1)}setLength(e){return this.normalize().multiplyScalar(e)}lerp(e,t){return this.x+=(e.x-this.x)*t,this.y+=(e.y-this.y)*t,this.z+=(e.z-this.z)*t,this.w+=(e.w-this.w)*t,this}lerpVectors(e,t,n){return this.x=e.x+(t.x-e.x)*n,this.y=e.y+(t.y-e.y)*n,this.z=e.z+(t.z-e.z)*n,this.w=e.w+(t.w-e.w)*n,this}equals(e){return e.x===this.x&&e.y===this.y&&e.z===this.z&&e.w===this.w}fromArray(e,t=0){return this.x=e[t],this.y=e[t+1],this.z=e[t+2],this.w=e[t+3],this}toArray(e=[],t=0){return e[t]=this.x,e[t+1]=this.y,e[t+2]=this.z,e[t+3]=this.w,e}fromBufferAttribute(e,t){return this.x=e.getX(t),this.y=e.getY(t),this.z=e.getZ(t),this.w=e.getW(t),this}random(){return this.x=Math.random(),this.y=Math.random(),this.z=Math.random(),this.w=Math.random(),this}*[Symbol.iterator](){yield this.x,yield this.y,yield this.z,yield this.w}},en=class extends ot{constructor(e=1,t=1,n={}){super(),n=Object.assign({generateMipmaps:!1,internalFormat:null,minFilter:s,depthBuffer:!0,stencilBuffer:!1,resolveColorBuffer:!0,resolveDepthBuffer:!0,resolveStencilBuffer:!0,storeMultisampledColorBuffer:!0,storeMultisampledDepthBuffer:!0,storeMultisampledStencilBuffer:!0,depthTexture:null,samples:0,count:1,depth:1,multiview:!1,useArrayDepthTexture:!1},n),this.isRenderTarget=!0,this.width=e,this.height=t,this.depth=n.depth,this.scissor=new $t(0,0,e,t),this.scissorTest=!1,this.viewport=new $t(0,0,e,t),this.textures=[];let r=n.count;for(let i=0;i<r;i++)this.textures[i]=new Qt({width:e,height:t,depth:n.depth}),this.textures[i].isRenderTargetTexture=!0,this.textures[i].renderTarget=this;this._setTextureOptions(n),this.depthBuffer=n.depthBuffer,this.stencilBuffer=n.stencilBuffer,this.resolveColorBuffer=n.resolveColorBuffer,this.resolveDepthBuffer=n.resolveDepthBuffer,this.resolveStencilBuffer=n.resolveStencilBuffer,this.storeMultisampledColorBuffer=n.storeMultisampledColorBuffer,this.storeMultisampledDepthBuffer=n.storeMultisampledDepthBuffer,this.storeMultisampledStencilBuffer=n.storeMultisampledStencilBuffer,this._depthTexture=null,this.depthTexture=n.depthTexture,this.samples=n.samples,this.multiview=n.multiview,this.useArrayDepthTexture=n.useArrayDepthTexture}_setTextureOptions(e={}){let t={minFilter:s,generateMipmaps:!1,flipY:!1,internalFormat:null};e.mapping!==void 0&&(t.mapping=e.mapping),e.wrapS!==void 0&&(t.wrapS=e.wrapS),e.wrapT!==void 0&&(t.wrapT=e.wrapT),e.wrapR!==void 0&&(t.wrapR=e.wrapR),e.magFilter!==void 0&&(t.magFilter=e.magFilter),e.minFilter!==void 0&&(t.minFilter=e.minFilter),e.format!==void 0&&(t.format=e.format),e.type!==void 0&&(t.type=e.type),e.anisotropy!==void 0&&(t.anisotropy=e.anisotropy),e.colorSpace!==void 0&&(t.colorSpace=e.colorSpace),e.flipY!==void 0&&(t.flipY=e.flipY),e.generateMipmaps!==void 0&&(t.generateMipmaps=e.generateMipmaps),e.mipmapsAutoUpdate!==void 0&&(t.mipmapsAutoUpdate=e.mipmapsAutoUpdate),e.internalFormat!==void 0&&(t.internalFormat=e.internalFormat);for(let e=0;e<this.textures.length;e++)this.textures[e].setValues(t)}get texture(){return this.textures[0]}set texture(e){this.textures[0]=e}set depthTexture(e){this._depthTexture!==null&&this._depthTexture.renderTarget===this&&(this._depthTexture.renderTarget=null),e!==null&&e.renderTarget===null&&(e.renderTarget=this),this._depthTexture=e}get depthTexture(){return this._depthTexture}setSize(e,t,n=1){if(this.width!==e||this.height!==t||this.depth!==n){this.width=e,this.height=t,this.depth=n;for(let r=0,i=this.textures.length;r<i;r++)this.textures[r].image.width=e,this.textures[r].image.height=t,this.textures[r].image.depth=n,this.textures[r].isData3DTexture!==!0&&(this.textures[r].isArrayTexture=this.textures[r].image.depth>1);this.dispose()}this.viewport.set(0,0,e,t),this.scissor.set(0,0,e,t)}clone(){return new this.constructor().copy(this)}copy(e){this.width=e.width,this.height=e.height,this.depth=e.depth,this.scissor.copy(e.scissor),this.scissorTest=e.scissorTest,this.viewport.copy(e.viewport),this.textures.length=0;for(let t=0,n=e.textures.length;t<n;t++){this.textures[t]=e.textures[t].clone(),this.textures[t].isRenderTargetTexture=!0,this.textures[t].renderTarget=this;let n=Object.assign({},e.textures[t].image);this.textures[t].source=new Jt(n)}if(this.depthBuffer=e.depthBuffer,this.stencilBuffer=e.stencilBuffer,this.resolveColorBuffer=e.resolveColorBuffer,this.resolveDepthBuffer=e.resolveDepthBuffer,this.resolveStencilBuffer=e.resolveStencilBuffer,this.storeMultisampledColorBuffer=e.storeMultisampledColorBuffer,this.storeMultisampledDepthBuffer=e.storeMultisampledDepthBuffer,this.storeMultisampledStencilBuffer=e.storeMultisampledStencilBuffer,e.depthTexture!==null){if(e.depthTexture.renderTarget===e){let t=e.depthTexture.clone();t.renderTarget=null,this.depthTexture=t}else this.depthTexture=e.depthTexture}else this.depthTexture=null;return this.samples=e.samples,this.multiview=e.multiview,this.useArrayDepthTexture=e.useArrayDepthTexture,this}dispose(){this.dispatchEvent({type:`dispose`})}},tn=class extends en{constructor(e=1,t=1,n={}){super(e,t,n),this.isWebGLRenderTarget=!0}},nn=class extends Qt{constructor(e=null,t=1,r=1,a=1){super(null),this.isDataArrayTexture=!0,this.image={data:e,width:t,height:r,depth:a},this.magFilter=i,this.minFilter=i,this.wrapR=n,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1,this.layerUpdates=new Set}copy(e){return super.copy(e),this.wrapR=e.wrapR,this}addLayerUpdate(e){this.layerUpdates.add(e)}clearLayerUpdates(){this.layerUpdates.clear()}},rn=class extends Qt{constructor(e=null,t=1,r=1,a=1){super(null),this.isData3DTexture=!0,this.image={data:e,width:t,height:r,depth:a},this.magFilter=i,this.minFilter=i,this.wrapR=n,this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}copy(e){return super.copy(e),this.wrapR=e.wrapR,this}},H=class e{static{this.prototype.isMatrix4=!0}constructor(e,t,n,r,i,a,o,s,c,l,u,d,f,p,m,h){this.elements=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],e!==void 0&&this.set(e,t,n,r,i,a,o,s,c,l,u,d,f,p,m,h)}set(e,t,n,r,i,a,o,s,c,l,u,d,f,p,m,h){let g=this.elements;return g[0]=e,g[4]=t,g[8]=n,g[12]=r,g[1]=i,g[5]=a,g[9]=o,g[13]=s,g[2]=c,g[6]=l,g[10]=u,g[14]=d,g[3]=f,g[7]=p,g[11]=m,g[15]=h,this}identity(){return this.set(1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1),this}clone(){return new e().fromArray(this.elements)}copy(e){let t=this.elements,n=e.elements;return t[0]=n[0],t[1]=n[1],t[2]=n[2],t[3]=n[3],t[4]=n[4],t[5]=n[5],t[6]=n[6],t[7]=n[7],t[8]=n[8],t[9]=n[9],t[10]=n[10],t[11]=n[11],t[12]=n[12],t[13]=n[13],t[14]=n[14],t[15]=n[15],this}copyPosition(e){let t=this.elements,n=e.elements;return t[12]=n[12],t[13]=n[13],t[14]=n[14],this}setFromMatrix3(e){let t=e.elements;return this.set(t[0],t[3],t[6],0,t[1],t[4],t[7],0,t[2],t[5],t[8],0,0,0,0,1),this}extractBasis(e,t,n){return this.determinantAffine()===0?(e.set(1,0,0),t.set(0,1,0),n.set(0,0,1),this):(e.setFromMatrixColumn(this,0),t.setFromMatrixColumn(this,1),n.setFromMatrixColumn(this,2),this)}makeBasis(e,t,n){return this.set(e.x,t.x,n.x,0,e.y,t.y,n.y,0,e.z,t.z,n.z,0,0,0,0,1),this}extractRotation(e){if(e.determinantAffine()===0)return this.identity();let t=this.elements,n=e.elements,r=1/an.setFromMatrixColumn(e,0).length(),i=1/an.setFromMatrixColumn(e,1).length(),a=1/an.setFromMatrixColumn(e,2).length();return t[0]=n[0]*r,t[1]=n[1]*r,t[2]=n[2]*r,t[3]=0,t[4]=n[4]*i,t[5]=n[5]*i,t[6]=n[6]*i,t[7]=0,t[8]=n[8]*a,t[9]=n[9]*a,t[10]=n[10]*a,t[11]=0,t[12]=0,t[13]=0,t[14]=0,t[15]=1,this}makeRotationFromEuler(e){let t=this.elements,n=e.x,r=e.y,i=e.z,a=Math.cos(n),o=Math.sin(n),s=Math.cos(r),c=Math.sin(r),l=Math.cos(i),u=Math.sin(i);if(e.order===`XYZ`){let e=a*l,n=a*u,r=o*l,i=o*u;t[0]=s*l,t[4]=-s*u,t[8]=c,t[1]=n+r*c,t[5]=e-i*c,t[9]=-o*s,t[2]=i-e*c,t[6]=r+n*c,t[10]=a*s}else if(e.order===`YXZ`){let e=s*l,n=s*u,r=c*l,i=c*u;t[0]=e+i*o,t[4]=r*o-n,t[8]=a*c,t[1]=a*u,t[5]=a*l,t[9]=-o,t[2]=n*o-r,t[6]=i+e*o,t[10]=a*s}else if(e.order===`ZXY`){let e=s*l,n=s*u,r=c*l,i=c*u;t[0]=e-i*o,t[4]=-a*u,t[8]=r+n*o,t[1]=n+r*o,t[5]=a*l,t[9]=i-e*o,t[2]=-a*c,t[6]=o,t[10]=a*s}else if(e.order===`ZYX`){let e=a*l,n=a*u,r=o*l,i=o*u;t[0]=s*l,t[4]=r*c-n,t[8]=e*c+i,t[1]=s*u,t[5]=i*c+e,t[9]=n*c-r,t[2]=-c,t[6]=o*s,t[10]=a*s}else if(e.order===`YZX`){let e=a*s,n=a*c,r=o*s,i=o*c;t[0]=s*l,t[4]=i-e*u,t[8]=r*u+n,t[1]=u,t[5]=a*l,t[9]=-o*l,t[2]=-c*l,t[6]=n*u+r,t[10]=e-i*u}else if(e.order===`XZY`){let e=a*s,n=a*c,r=o*s,i=o*c;t[0]=s*l,t[4]=-u,t[8]=c*l,t[1]=e*u+i,t[5]=a*l,t[9]=n*u-r,t[2]=r*u-n,t[6]=o*l,t[10]=i*u+e}return t[3]=0,t[7]=0,t[11]=0,t[12]=0,t[13]=0,t[14]=0,t[15]=1,this}makeRotationFromQuaternion(e){return this.compose(sn,e,cn)}lookAt(e,t,n){let r=this.elements;return dn.subVectors(e,t),dn.lengthSq()===0&&(dn.z=1),dn.normalize(),ln.crossVectors(n,dn),ln.lengthSq()===0&&(Math.abs(n.z)===1?dn.x+=1e-4:dn.z+=1e-4,dn.normalize(),ln.crossVectors(n,dn)),ln.normalize(),un.crossVectors(dn,ln),r[0]=ln.x,r[4]=un.x,r[8]=dn.x,r[1]=ln.y,r[5]=un.y,r[9]=dn.y,r[2]=ln.z,r[6]=un.z,r[10]=dn.z,this}multiply(e){return this.multiplyMatrices(this,e)}premultiply(e){return this.multiplyMatrices(e,this)}multiplyMatrices(e,t){let n=e.elements,r=t.elements,i=this.elements,a=n[0],o=n[4],s=n[8],c=n[12],l=n[1],u=n[5],d=n[9],f=n[13],p=n[2],m=n[6],h=n[10],g=n[14],_=n[3],v=n[7],y=n[11],b=n[15],x=r[0],S=r[4],C=r[8],w=r[12],T=r[1],E=r[5],D=r[9],O=r[13],k=r[2],A=r[6],ee=r[10],te=r[14],ne=r[3],j=r[7],re=r[11],M=r[15];return i[0]=a*x+o*T+s*k+c*ne,i[4]=a*S+o*E+s*A+c*j,i[8]=a*C+o*D+s*ee+c*re,i[12]=a*w+o*O+s*te+c*M,i[1]=l*x+u*T+d*k+f*ne,i[5]=l*S+u*E+d*A+f*j,i[9]=l*C+u*D+d*ee+f*re,i[13]=l*w+u*O+d*te+f*M,i[2]=p*x+m*T+h*k+g*ne,i[6]=p*S+m*E+h*A+g*j,i[10]=p*C+m*D+h*ee+g*re,i[14]=p*w+m*O+h*te+g*M,i[3]=_*x+v*T+y*k+b*ne,i[7]=_*S+v*E+y*A+b*j,i[11]=_*C+v*D+y*ee+b*re,i[15]=_*w+v*O+y*te+b*M,this}multiplyScalar(e){let t=this.elements;return t[0]*=e,t[4]*=e,t[8]*=e,t[12]*=e,t[1]*=e,t[5]*=e,t[9]*=e,t[13]*=e,t[2]*=e,t[6]*=e,t[10]*=e,t[14]*=e,t[3]*=e,t[7]*=e,t[11]*=e,t[15]*=e,this}determinant(){let e=this.elements,t=e[0],n=e[4],r=e[8],i=e[12],a=e[1],o=e[5],s=e[9],c=e[13],l=e[2],u=e[6],d=e[10],f=e[14],p=e[3],m=e[7],h=e[11],g=e[15],_=s*f-c*d,v=o*f-c*u,y=o*d-s*u,b=a*f-c*l,x=a*d-s*l,S=a*u-o*l;return t*(m*_-h*v+g*y)-n*(p*_-h*b+g*x)+r*(p*v-m*b+g*S)-i*(p*y-m*x+h*S)}determinantAffine(){let e=this.elements,t=e[0],n=e[4],r=e[8],i=e[1],a=e[5],o=e[9],s=e[2],c=e[6],l=e[10];return t*(a*l-o*c)-n*(i*l-o*s)+r*(i*c-a*s)}transpose(){let e=this.elements,t;return t=e[1],e[1]=e[4],e[4]=t,t=e[2],e[2]=e[8],e[8]=t,t=e[6],e[6]=e[9],e[9]=t,t=e[3],e[3]=e[12],e[12]=t,t=e[7],e[7]=e[13],e[13]=t,t=e[11],e[11]=e[14],e[14]=t,this}setPosition(e,t,n){let r=this.elements;return e.isVector3?(r[12]=e.x,r[13]=e.y,r[14]=e.z):(r[12]=e,r[13]=t,r[14]=n),this}invert(){let e=this.elements,t=e[0],n=e[1],r=e[2],i=e[3],a=e[4],o=e[5],s=e[6],c=e[7],l=e[8],u=e[9],d=e[10],f=e[11],p=e[12],m=e[13],h=e[14],g=e[15],_=t*o-n*a,v=t*s-r*a,y=t*c-i*a,b=n*s-r*o,x=n*c-i*o,S=r*c-i*s,C=l*m-u*p,w=l*h-d*p,T=l*g-f*p,E=u*h-d*m,D=u*g-f*m,O=d*g-f*h,k=_*O-v*D+y*E+b*T-x*w+S*C;if(k===0)return this.set(0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0);let A=1/k;return e[0]=(o*O-s*D+c*E)*A,e[1]=(r*D-n*O-i*E)*A,e[2]=(m*S-h*x+g*b)*A,e[3]=(d*x-u*S-f*b)*A,e[4]=(s*T-a*O-c*w)*A,e[5]=(t*O-r*T+i*w)*A,e[6]=(h*y-p*S-g*v)*A,e[7]=(l*S-d*y+f*v)*A,e[8]=(a*D-o*T+c*C)*A,e[9]=(n*T-t*D-i*C)*A,e[10]=(p*x-m*y+g*_)*A,e[11]=(u*y-l*x-f*_)*A,e[12]=(o*w-a*E-s*C)*A,e[13]=(t*E-n*w+r*C)*A,e[14]=(m*v-p*b-h*_)*A,e[15]=(l*b-u*v+d*_)*A,this}scale(e){let t=this.elements,n=e.x,r=e.y,i=e.z;return t[0]*=n,t[4]*=r,t[8]*=i,t[1]*=n,t[5]*=r,t[9]*=i,t[2]*=n,t[6]*=r,t[10]*=i,t[3]*=n,t[7]*=r,t[11]*=i,this}getMaxScaleOnAxis(){let e=this.elements,t=e[0]*e[0]+e[1]*e[1]+e[2]*e[2],n=e[4]*e[4]+e[5]*e[5]+e[6]*e[6],r=e[8]*e[8]+e[9]*e[9]+e[10]*e[10];return Math.sqrt(Math.max(t,n,r))}makeTranslation(e,t,n){return e.isVector3?this.set(1,0,0,e.x,0,1,0,e.y,0,0,1,e.z,0,0,0,1):this.set(1,0,0,e,0,1,0,t,0,0,1,n,0,0,0,1),this}makeRotationX(e){let t=Math.cos(e),n=Math.sin(e);return this.set(1,0,0,0,0,t,-n,0,0,n,t,0,0,0,0,1),this}makeRotationY(e){let t=Math.cos(e),n=Math.sin(e);return this.set(t,0,n,0,0,1,0,0,-n,0,t,0,0,0,0,1),this}makeRotationZ(e){let t=Math.cos(e),n=Math.sin(e);return this.set(t,-n,0,0,n,t,0,0,0,0,1,0,0,0,0,1),this}makeRotationAxis(e,t){let n=Math.cos(t),r=Math.sin(t),i=1-n,a=e.x,o=e.y,s=e.z,c=i*a,l=i*o;return this.set(c*a+n,c*o-r*s,c*s+r*o,0,c*o+r*s,l*o+n,l*s-r*a,0,c*s-r*o,l*s+r*a,i*s*s+n,0,0,0,0,1),this}makeScale(e,t,n){return this.set(e,0,0,0,0,t,0,0,0,0,n,0,0,0,0,1),this}makeShear(e,t,n,r,i,a){return this.set(1,n,i,0,e,1,a,0,t,r,1,0,0,0,0,1),this}compose(e,t,n){let r=this.elements,i=t._x,a=t._y,o=t._z,s=t._w,c=i+i,l=a+a,u=o+o,d=i*c,f=i*l,p=i*u,m=a*l,h=a*u,g=o*u,_=s*c,v=s*l,y=s*u,b=n.x,x=n.y,S=n.z;return r[0]=(1-(m+g))*b,r[1]=(f+y)*b,r[2]=(p-v)*b,r[3]=0,r[4]=(f-y)*x,r[5]=(1-(d+g))*x,r[6]=(h+_)*x,r[7]=0,r[8]=(p+v)*S,r[9]=(h-_)*S,r[10]=(1-(d+m))*S,r[11]=0,r[12]=e.x,r[13]=e.y,r[14]=e.z,r[15]=1,this}decompose(e,t,n){let r=this.elements;e.x=r[12],e.y=r[13],e.z=r[14];let i=this.determinantAffine();if(i===0)return n.set(1,1,1),t.identity(),this;let a=an.set(r[0],r[1],r[2]).length(),o=an.set(r[4],r[5],r[6]).length(),s=an.set(r[8],r[9],r[10]).length();i<0&&(a=-a),on.copy(this);let c=1/a,l=1/o,u=1/s;return on.elements[0]*=c,on.elements[1]*=c,on.elements[2]*=c,on.elements[4]*=l,on.elements[5]*=l,on.elements[6]*=l,on.elements[8]*=u,on.elements[9]*=u,on.elements[10]*=u,t.setFromRotationMatrix(on),n.x=a,n.y=o,n.z=s,this}makePerspective(e,t,n,r,i,a,o=Ye,s=!1){let c=this.elements,l=2*i/(t-e),u=2*i/(n-r),d=(t+e)/(t-e),f=(n+r)/(n-r),p,m;if(s)p=i/(a-i),m=a*i/(a-i);else if(o===2e3)p=-(a+i)/(a-i),m=-2*a*i/(a-i);else if(o===2001)p=-a/(a-i),m=-a*i/(a-i);else throw Error(`THREE.Matrix4.makePerspective(): Invalid coordinate system: `+o);return c[0]=l,c[4]=0,c[8]=d,c[12]=0,c[1]=0,c[5]=u,c[9]=f,c[13]=0,c[2]=0,c[6]=0,c[10]=p,c[14]=m,c[3]=0,c[7]=0,c[11]=-1,c[15]=0,this}makeOrthographic(e,t,n,r,i,a,o=Ye,s=!1){let c=this.elements,l=2/(t-e),u=2/(n-r),d=-(t+e)/(t-e),f=-(n+r)/(n-r),p,m;if(s)p=1/(a-i),m=a/(a-i);else if(o===2e3)p=-2/(a-i),m=-(a+i)/(a-i);else if(o===2001)p=-1/(a-i),m=-i/(a-i);else throw Error(`THREE.Matrix4.makeOrthographic(): Invalid coordinate system: `+o);return c[0]=l,c[4]=0,c[8]=0,c[12]=d,c[1]=0,c[5]=u,c[9]=0,c[13]=f,c[2]=0,c[6]=0,c[10]=p,c[14]=m,c[3]=0,c[7]=0,c[11]=0,c[15]=1,this}equals(e){let t=this.elements,n=e.elements;for(let e=0;e<16;e++)if(t[e]!==n[e])return!1;return!0}fromArray(e,t=0){for(let n=0;n<16;n++)this.elements[n]=e[n+t];return this}toArray(e=[],t=0){let n=this.elements;return e[t]=n[0],e[t+1]=n[1],e[t+2]=n[2],e[t+3]=n[3],e[t+4]=n[4],e[t+5]=n[5],e[t+6]=n[6],e[t+7]=n[7],e[t+8]=n[8],e[t+9]=n[9],e[t+10]=n[10],e[t+11]=n[11],e[t+12]=n[12],e[t+13]=n[13],e[t+14]=n[14],e[t+15]=n[15],e}},an=new V,on=new H,sn=new V(0,0,0),cn=new V(1,1,1),ln=new V,un=new V,dn=new V,fn=new H,pn=new Pt,mn=class e{constructor(t=0,n=0,r=0,i=e.DEFAULT_ORDER){this.isEuler=!0,this._x=t,this._y=n,this._z=r,this._order=i}get x(){return this._x}set x(e){this._x=e,this._onChangeCallback()}get y(){return this._y}set y(e){this._y=e,this._onChangeCallback()}get z(){return this._z}set z(e){this._z=e,this._onChangeCallback()}get order(){return this._order}set order(e){this._order=e,this._onChangeCallback()}set(e,t,n,r=this._order){return this._x=e,this._y=t,this._z=n,this._order=r,this._onChangeCallback(),this}clone(){return new this.constructor(this._x,this._y,this._z,this._order)}copy(e){return this._x=e._x,this._y=e._y,this._z=e._z,this._order=e._order,this._onChangeCallback(),this}setFromRotationMatrix(e,t=this._order,n=!0){let r=e.elements,i=r[0],a=r[4],o=r[8],s=r[1],c=r[5],l=r[9],u=r[2],d=r[6],f=r[10];switch(t){case`XYZ`:this._y=Math.asin(z(o,-1,1)),Math.abs(o)<.9999999?(this._x=Math.atan2(-l,f),this._z=Math.atan2(-a,i)):(this._x=Math.atan2(d,c),this._z=0);break;case`YXZ`:this._x=Math.asin(-z(l,-1,1)),Math.abs(l)<.9999999?(this._y=Math.atan2(o,f),this._z=Math.atan2(s,c)):(this._y=Math.atan2(-u,i),this._z=0);break;case`ZXY`:this._x=Math.asin(z(d,-1,1)),Math.abs(d)<.9999999?(this._y=Math.atan2(-u,f),this._z=Math.atan2(-a,c)):(this._y=0,this._z=Math.atan2(s,i));break;case`ZYX`:this._y=Math.asin(-z(u,-1,1)),Math.abs(u)<.9999999?(this._x=Math.atan2(d,f),this._z=Math.atan2(s,i)):(this._x=0,this._z=Math.atan2(-a,c));break;case`YZX`:this._z=Math.asin(z(s,-1,1)),Math.abs(s)<.9999999?(this._x=Math.atan2(-l,c),this._y=Math.atan2(-u,i)):(this._x=0,this._y=Math.atan2(o,f));break;case`XZY`:this._z=Math.asin(-z(a,-1,1)),Math.abs(a)<.9999999?(this._x=Math.atan2(d,c),this._y=Math.atan2(o,i)):(this._x=Math.atan2(-l,f),this._y=0);break;default:L(`Euler: .setFromRotationMatrix() encountered an unknown order: `+t)}return this._order=t,n===!0&&this._onChangeCallback(),this}setFromQuaternion(e,t,n){return fn.makeRotationFromQuaternion(e),this.setFromRotationMatrix(fn,t,n)}setFromVector3(e,t=this._order){return this.set(e.x,e.y,e.z,t)}reorder(e){return pn.setFromEuler(this),this.setFromQuaternion(pn,e)}equals(e){return e._x===this._x&&e._y===this._y&&e._z===this._z&&e._order===this._order}fromArray(e){return this._x=e[0],this._y=e[1],this._z=e[2],e[3]!==void 0&&(this._order=e[3]),this._onChangeCallback(),this}toArray(e=[],t=0){return e[t]=this._x,e[t+1]=this._y,e[t+2]=this._z,e[t+3]=this._order,e}_onChange(e){return this._onChangeCallback=e,this}_onChangeCallback(){}*[Symbol.iterator](){yield this._x,yield this._y,yield this._z,yield this._order}};mn.DEFAULT_ORDER=`XYZ`;var hn=class{constructor(){this.mask=1}set(e){this.mask=1<<e>>>0}enable(e){this.mask|=1<<e}enableAll(){this.mask=-1}toggle(e){this.mask^=1<<e}disable(e){this.mask&=~(1<<e)}disableAll(){this.mask=0}test(e){return(this.mask&e.mask)!==0}isEnabled(e){return!!(this.mask&1<<e)}},gn=0,_n=new V,vn=new Pt,yn=new H,bn=new V,xn=new V,Sn=new V,Cn=new Pt,wn=new V(1,0,0),Tn=new V(0,1,0),En=new V(0,0,1),Dn={type:`added`},On={type:`removed`},kn={type:`childadded`,child:null},An={type:`childremoved`,child:null},jn=class e extends ot{constructor(){super(),this.isObject3D=!0,Object.defineProperty(this,"id",{value:gn++}),this.uuid=dt(),this.name=``,this.type=`Object3D`,this.parent=null,this.children=[],this.up=e.DEFAULT_UP.clone();let t=new V,n=new mn,r=new Pt,i=new V(1,1,1);function a(){r.setFromEuler(n,!1)}function o(){n.setFromQuaternion(r,void 0,!1)}n._onChange(a),r._onChange(o),Object.defineProperties(this,{position:{configurable:!0,enumerable:!0,value:t},rotation:{configurable:!0,enumerable:!0,value:n},quaternion:{configurable:!0,enumerable:!0,value:r},scale:{configurable:!0,enumerable:!0,value:i},modelViewMatrix:{value:new H},normalMatrix:{value:new Lt}}),this.matrix=new H,this.matrixWorld=new H,this.matrixAutoUpdate=e.DEFAULT_MATRIX_AUTO_UPDATE,this.matrixWorldAutoUpdate=e.DEFAULT_MATRIX_WORLD_AUTO_UPDATE,this.matrixWorldNeedsUpdate=!1,this.layers=new hn,this.visible=!0,this.castShadow=!1,this.receiveShadow=!1,this.frustumCulled=!0,this.renderOrder=0,this.animations=[],this.customDepthMaterial=void 0,this.customDistanceMaterial=void 0,this.static=!1,this.userData={},this.pivot=null}onBeforeShadow(){}onAfterShadow(){}onBeforeRender(){}onAfterRender(){}applyMatrix4(e){this.matrixAutoUpdate&&this.updateMatrix(),this.matrix.premultiply(e),this.matrix.decompose(this.position,this.quaternion,this.scale),this.pivot!==null&&this.position.copy(this.pivot).applyMatrix4(this.matrix).sub(this.pivot)}applyQuaternion(e){return this.quaternion.premultiply(e),this}setRotationFromAxisAngle(e,t){this.quaternion.setFromAxisAngle(e,t)}setRotationFromEuler(e){this.quaternion.setFromEuler(e,!0)}setRotationFromMatrix(e){this.quaternion.setFromRotationMatrix(e)}setRotationFromQuaternion(e){this.quaternion.copy(e)}rotateOnAxis(e,t){return vn.setFromAxisAngle(e,t),this.quaternion.multiply(vn),this}rotateOnWorldAxis(e,t){return vn.setFromAxisAngle(e,t),this.quaternion.premultiply(vn),this}rotateX(e){return this.rotateOnAxis(wn,e)}rotateY(e){return this.rotateOnAxis(Tn,e)}rotateZ(e){return this.rotateOnAxis(En,e)}translateOnAxis(e,t){return _n.copy(e).applyQuaternion(this.quaternion),this.position.add(_n.multiplyScalar(t)),this}translateX(e){return this.translateOnAxis(wn,e)}translateY(e){return this.translateOnAxis(Tn,e)}translateZ(e){return this.translateOnAxis(En,e)}localToWorld(e){return this.updateWorldMatrix(!0,!1),e.applyMatrix4(this.matrixWorld)}worldToLocal(e){return this.updateWorldMatrix(!0,!1),e.applyMatrix4(yn.copy(this.matrixWorld).invert())}lookAt(e,t,n){e.isVector3?bn.copy(e):bn.set(e,t,n);let r=this.parent;this.updateWorldMatrix(!0,!1),xn.setFromMatrixPosition(this.matrixWorld),this.isCamera||this.isLight?yn.lookAt(xn,bn,this.up):yn.lookAt(bn,xn,this.up),this.quaternion.setFromRotationMatrix(yn),r&&(yn.extractRotation(r.matrixWorld),vn.setFromRotationMatrix(yn),this.quaternion.premultiply(vn.invert()))}add(e){if(arguments.length>1){for(let e=0;e<arguments.length;e++)this.add(arguments[e]);return this}return e===this?(R(`Object3D.add: object can't be added as a child of itself.`,e),this):(e&&e.isObject3D?(e.removeFromParent(),e.parent=this,this.children.push(e),e.dispatchEvent(Dn),kn.child=e,this.dispatchEvent(kn),kn.child=null):R(`Object3D.add: object not an instance of THREE.Object3D.`,e),this)}remove(e){if(arguments.length>1){for(let e=0;e<arguments.length;e++)this.remove(arguments[e]);return this}let t=this.children.indexOf(e);return t!==-1&&(e.parent=null,this.children.splice(t,1),e.dispatchEvent(On),An.child=e,this.dispatchEvent(An),An.child=null),this}removeFromParent(){let e=this.parent;return e!==null&&e.remove(this),this}clear(){return this.remove(...this.children)}attach(e){return this.updateWorldMatrix(!0,!1),yn.copy(this.matrixWorld).invert(),e.parent!==null&&(e.parent.updateWorldMatrix(!0,!1),yn.multiply(e.parent.matrixWorld)),e.applyMatrix4(yn),e.removeFromParent(),e.parent=this,this.children.push(e),e.updateWorldMatrix(!1,!0),e.dispatchEvent(Dn),kn.child=e,this.dispatchEvent(kn),kn.child=null,this}getObjectById(e){return this.getObjectByProperty(`id`,e)}getObjectByName(e){return this.getObjectByProperty(`name`,e)}getObjectByProperty(e,t){if(this[e]===t)return this;for(let n=0,r=this.children.length;n<r;n++){let r=this.children[n].getObjectByProperty(e,t);if(r!==void 0)return r}}getObjectsByProperty(e,t,n=[]){this[e]===t&&n.push(this);let r=this.children;for(let i=0,a=r.length;i<a;i++)r[i].getObjectsByProperty(e,t,n);return n}getWorldPosition(e){return this.updateWorldMatrix(!0,!1),e.setFromMatrixPosition(this.matrixWorld)}getWorldQuaternion(e){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(xn,e,Sn),e}getWorldScale(e){return this.updateWorldMatrix(!0,!1),this.matrixWorld.decompose(xn,Cn,e),e}getWorldDirection(e){this.updateWorldMatrix(!0,!1);let t=this.matrixWorld.elements;return e.set(t[8],t[9],t[10]).normalize()}raycast(){}intersectsFrustum(){return!0}traverse(e){e(this);let t=this.children;for(let n=0,r=t.length;n<r;n++)t[n].traverse(e)}traverseVisible(e){if(this.visible===!1)return;e(this);let t=this.children;for(let n=0,r=t.length;n<r;n++)t[n].traverseVisible(e)}traverseAncestors(e){let t=this.parent;t!==null&&(e(t),t.traverseAncestors(e))}updateMatrix(){this.matrix.compose(this.position,this.quaternion,this.scale);let e=this.pivot;if(e!==null){let t=e.x,n=e.y,r=e.z,i=this.matrix.elements;i[12]+=t-i[0]*t-i[4]*n-i[8]*r,i[13]+=n-i[1]*t-i[5]*n-i[9]*r,i[14]+=r-i[2]*t-i[6]*n-i[10]*r}this.matrixWorldNeedsUpdate=!0}updateMatrixWorld(e){this.matrixAutoUpdate&&this.updateMatrix(),(this.matrixWorldNeedsUpdate||e)&&(this.matrixWorldAutoUpdate===!0&&(this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix)),this.matrixWorldNeedsUpdate=!1,e=!0);let t=this.children;for(let n=0,r=t.length;n<r;n++)t[n].updateMatrixWorld(e)}updateWorldMatrix(e,t,n=!1){let r=this.parent;if(e===!0&&r!==null&&r.updateWorldMatrix(!0,!1),this.matrixAutoUpdate&&this.updateMatrix(),(this.matrixWorldNeedsUpdate||n)&&(this.matrixWorldAutoUpdate===!0&&(this.parent===null?this.matrixWorld.copy(this.matrix):this.matrixWorld.multiplyMatrices(this.parent.matrixWorld,this.matrix)),this.matrixWorldNeedsUpdate=!1,n=!0),t===!0){let e=this.children;for(let t=0,r=e.length;t<r;t++)e[t].updateWorldMatrix(!1,!0,n)}}toJSON(e){let t=e===void 0||typeof e==`string`,n={};t&&(e={geometries:{},materials:{},textures:{},images:{},shapes:{},skeletons:{},animations:{},nodes:{}},n.metadata={version:4.7,type:`Object`,generator:`Object3D.toJSON`});let r={};r.uuid=this.uuid,r.type=this.type,r.name=this.name,r.castShadow=this.castShadow,r.receiveShadow=this.receiveShadow,r.visible=this.visible,r.frustumCulled=this.frustumCulled,r.renderOrder=this.renderOrder,r.static=this.static,r.matrixAutoUpdate=this.matrixAutoUpdate,Object.keys(this.userData).length>0&&(r.userData=this.userData),r.layers=this.layers.mask,r.matrix=this.matrix.toArray(),r.up=this.up.toArray(),this.pivot!==null&&(r.pivot=this.pivot.toArray()),this.morphTargetDictionary!==void 0&&(r.morphTargetDictionary=Object.assign({},this.morphTargetDictionary)),this.morphTargetInfluences!==void 0&&(r.morphTargetInfluences=this.morphTargetInfluences.slice()),this.isInstancedMesh&&(r.type=`InstancedMesh`,r.count=this.count,r.instanceMatrix=this.instanceMatrix.toJSON(),this.instanceColor!==null&&(r.instanceColor=this.instanceColor.toJSON())),this.isBatchedMesh&&(r.type=`BatchedMesh`,r.perObjectFrustumCulled=this.perObjectFrustumCulled,r.sortObjects=this.sortObjects,r.drawRanges=this._drawRanges,r.reservedRanges=this._reservedRanges,r.geometryInfo=this._geometryInfo.map(e=>({...e,boundingBox:e.boundingBox?e.boundingBox.toJSON():void 0,boundingSphere:e.boundingSphere?e.boundingSphere.toJSON():void 0})),r.instanceInfo=this._instanceInfo.map(e=>({...e})),r.availableInstanceIds=this._availableInstanceIds.slice(),r.availableGeometryIds=this._availableGeometryIds.slice(),r.nextIndexStart=this._nextIndexStart,r.nextVertexStart=this._nextVertexStart,r.geometryCount=this._geometryCount,r.maxInstanceCount=this._maxInstanceCount,r.maxVertexCount=this._maxVertexCount,r.maxIndexCount=this._maxIndexCount,r.geometryInitialized=this._geometryInitialized,r.matricesTexture=this._matricesTexture.toJSON(e),r.indirectTexture=this._indirectTexture.toJSON(e),this._colorsTexture!==null&&(r.colorsTexture=this._colorsTexture.toJSON(e)),this.boundingSphere!==null&&(r.boundingSphere=this.boundingSphere.toJSON()),this.boundingBox!==null&&(r.boundingBox=this.boundingBox.toJSON()));function i(t,n){return t[n.uuid]===void 0&&(t[n.uuid]=n.toJSON(e)),n.uuid}if(this.isScene)this.background&&(this.background.isColor?r.background=this.background.toJSON():this.background.isTexture&&(r.background=this.background.toJSON(e).uuid)),this.environment&&this.environment.isTexture&&this.environment.isRenderTargetTexture!==!0&&(r.environment=this.environment.toJSON(e).uuid);else if(this.isMesh||this.isLine||this.isPoints){r.geometry=i(e.geometries,this.geometry);let t=this.geometry.parameters;if(t!==void 0&&t.shapes!==void 0){let n=t.shapes;if(Array.isArray(n))for(let t=0,r=n.length;t<r;t++){let r=n[t];i(e.shapes,r)}else i(e.shapes,n)}}if(this.isSkinnedMesh&&(r.bindMode=this.bindMode,r.bindMatrix=this.bindMatrix.toArray(),this.skeleton!==void 0&&(i(e.skeletons,this.skeleton),r.skeleton=this.skeleton.uuid)),this.material!==void 0){if(Array.isArray(this.material)){let t=[];for(let n=0,r=this.material.length;n<r;n++)t.push(i(e.materials,this.material[n]));r.material=t}else r.material=i(e.materials,this.material)}if(this.children.length>0){r.children=[];for(let t=0;t<this.children.length;t++)r.children.push(this.children[t].toJSON(e).object)}if(this.animations.length>0){r.animations=[];for(let t=0;t<this.animations.length;t++){let n=this.animations[t];r.animations.push(i(e.animations,n))}}if(t){let t=a(e.geometries),r=a(e.materials),i=a(e.textures),o=a(e.images),s=a(e.shapes),c=a(e.skeletons),l=a(e.animations),u=a(e.nodes);t.length>0&&(n.geometries=t),r.length>0&&(n.materials=r),i.length>0&&(n.textures=i),o.length>0&&(n.images=o),s.length>0&&(n.shapes=s),c.length>0&&(n.skeletons=c),l.length>0&&(n.animations=l),u.length>0&&(n.nodes=u)}return n.object=r,n;function a(e){let t=[];for(let n in e){let r=e[n];delete r.metadata,t.push(r)}return t}}clone(e){return new this.constructor().copy(this,e)}copy(e,t=!0){if(this.name=e.name,this.up.copy(e.up),this.position.copy(e.position),this.rotation.order=e.rotation.order,this.quaternion.copy(e.quaternion),this.scale.copy(e.scale),this.pivot=e.pivot===null?null:e.pivot.clone(),this.matrix.copy(e.matrix),this.matrixWorld.copy(e.matrixWorld),this.matrixAutoUpdate=e.matrixAutoUpdate,this.matrixWorldAutoUpdate=e.matrixWorldAutoUpdate,this.matrixWorldNeedsUpdate=e.matrixWorldNeedsUpdate,this.layers.mask=e.layers.mask,this.visible=e.visible,this.castShadow=e.castShadow,this.receiveShadow=e.receiveShadow,this.frustumCulled=e.frustumCulled,this.renderOrder=e.renderOrder,this.static=e.static,this.animations=e.animations.slice(),this.userData=JSON.parse(JSON.stringify(e.userData)),t===!0)for(let t=0;t<e.children.length;t++){let n=e.children[t];this.add(n.clone())}return this}dispose(){this.dispatchEvent({type:`dispose`})}};jn.DEFAULT_UP=new V(0,1,0),jn.DEFAULT_MATRIX_AUTO_UPDATE=!0,jn.DEFAULT_MATRIX_WORLD_AUTO_UPDATE=!0;var U=class extends jn{constructor(){super(),this.isGroup=!0,this.type=`Group`}},Mn={type:`move`},Nn=class{constructor(){this._targetRay=null,this._grip=null,this._hand=null}getHandSpace(){return this._hand===null&&(this._hand=new U,this._hand.matrixAutoUpdate=!1,this._hand.visible=!1,this._hand.joints={},this._hand.inputState={pinching:!1}),this._hand}getTargetRaySpace(){return this._targetRay===null&&(this._targetRay=new U,this._targetRay.matrixAutoUpdate=!1,this._targetRay.visible=!1,this._targetRay.hasLinearVelocity=!1,this._targetRay.linearVelocity=new V,this._targetRay.hasAngularVelocity=!1,this._targetRay.angularVelocity=new V),this._targetRay}getGripSpace(){return this._grip===null&&(this._grip=new U,this._grip.matrixAutoUpdate=!1,this._grip.visible=!1,this._grip.hasLinearVelocity=!1,this._grip.linearVelocity=new V,this._grip.hasAngularVelocity=!1,this._grip.angularVelocity=new V,this._grip.eventsEnabled=!1),this._grip}dispatchEvent(e){return this._targetRay!==null&&this._targetRay.dispatchEvent(e),this._grip!==null&&this._grip.dispatchEvent(e),this._hand!==null&&this._hand.dispatchEvent(e),this}connect(e){if(e&&e.hand){let t=this._hand;if(t)for(let n of e.hand.values())this._getHandJoint(t,n)}return this.dispatchEvent({type:`connected`,data:e}),this}disconnect(e){return this.dispatchEvent({type:`disconnected`,data:e}),this._targetRay!==null&&(this._targetRay.visible=!1),this._grip!==null&&(this._grip.visible=!1),this._hand!==null&&(this._hand.visible=!1),this}update(e,t,n){let r=null,i=null,a=null,o=this._targetRay,s=this._grip,c=this._hand;if(e&&t.session.visibilityState!==`visible-blurred`){if(c&&e.hand){a=!0;for(let r of e.hand.values()){let e=t.getJointPose(r,n),i=this._getHandJoint(c,r);e!==null&&(i.matrix.fromArray(e.transform.matrix),i.matrix.decompose(i.position,i.quaternion,i.scale),i.matrixWorldNeedsUpdate=!0,i.jointRadius=e.radius),i.visible=e!==null}let r=c.joints[`index-finger-tip`],i=c.joints[`thumb-tip`],o=r.position.distanceTo(i.position);c.inputState.pinching&&o>.025?(c.inputState.pinching=!1,this.dispatchEvent({type:`pinchend`,handedness:e.handedness,target:this})):!c.inputState.pinching&&o<=.015&&(c.inputState.pinching=!0,this.dispatchEvent({type:`pinchstart`,handedness:e.handedness,target:this}))}else s!==null&&e.gripSpace&&(i=t.getPose(e.gripSpace,n),i!==null&&(s.matrix.fromArray(i.transform.matrix),s.matrix.decompose(s.position,s.quaternion,s.scale),s.matrixWorldNeedsUpdate=!0,i.linearVelocity?(s.hasLinearVelocity=!0,s.linearVelocity.copy(i.linearVelocity)):s.hasLinearVelocity=!1,i.angularVelocity?(s.hasAngularVelocity=!0,s.angularVelocity.copy(i.angularVelocity)):s.hasAngularVelocity=!1,s.eventsEnabled&&s.dispatchEvent({type:`gripUpdated`,data:e,target:this})));o!==null&&(r=t.getPose(e.targetRaySpace,n),r===null&&i!==null&&(r=i),r!==null&&(o.matrix.fromArray(r.transform.matrix),o.matrix.decompose(o.position,o.quaternion,o.scale),o.matrixWorldNeedsUpdate=!0,r.linearVelocity?(o.hasLinearVelocity=!0,o.linearVelocity.copy(r.linearVelocity)):o.hasLinearVelocity=!1,r.angularVelocity?(o.hasAngularVelocity=!0,o.angularVelocity.copy(r.angularVelocity)):o.hasAngularVelocity=!1,this.dispatchEvent(Mn)))}return o!==null&&(o.visible=r!==null),s!==null&&(s.visible=i!==null),c!==null&&(c.visible=a!==null),this}_getHandJoint(e,t){if(e.joints[t.jointName]===void 0){let n=new U;n.matrixAutoUpdate=!1,n.visible=!1,e.joints[t.jointName]=n,e.add(n)}return e.joints[t.jointName]}},Pn={aliceblue:15792383,antiquewhite:16444375,aqua:65535,aquamarine:8388564,azure:15794175,beige:16119260,bisque:16770244,black:0,blanchedalmond:16772045,blue:255,blueviolet:9055202,brown:10824234,burlywood:14596231,cadetblue:6266528,chartreuse:8388352,chocolate:13789470,coral:16744272,cornflowerblue:6591981,cornsilk:16775388,crimson:14423100,cyan:65535,darkblue:139,darkcyan:35723,darkgoldenrod:12092939,darkgray:11119017,darkgreen:25600,darkgrey:11119017,darkkhaki:12433259,darkmagenta:9109643,darkolivegreen:5597999,darkorange:16747520,darkorchid:10040012,darkred:9109504,darksalmon:15308410,darkseagreen:9419919,darkslateblue:4734347,darkslategray:3100495,darkslategrey:3100495,darkturquoise:52945,darkviolet:9699539,deeppink:16716947,deepskyblue:49151,dimgray:6908265,dimgrey:6908265,dodgerblue:2003199,firebrick:11674146,floralwhite:16775920,forestgreen:2263842,fuchsia:16711935,gainsboro:14474460,ghostwhite:16316671,gold:16766720,goldenrod:14329120,gray:8421504,green:32768,greenyellow:11403055,grey:8421504,honeydew:15794160,hotpink:16738740,indianred:13458524,indigo:4915330,ivory:16777200,khaki:15787660,lavender:15132410,lavenderblush:16773365,lawngreen:8190976,lemonchiffon:16775885,lightblue:11393254,lightcoral:15761536,lightcyan:14745599,lightgoldenrodyellow:16448210,lightgray:13882323,lightgreen:9498256,lightgrey:13882323,lightpink:16758465,lightsalmon:16752762,lightseagreen:2142890,lightskyblue:8900346,lightslategray:7833753,lightslategrey:7833753,lightsteelblue:11584734,lightyellow:16777184,lime:65280,limegreen:3329330,linen:16445670,magenta:16711935,maroon:8388608,mediumaquamarine:6737322,mediumblue:205,mediumorchid:12211667,mediumpurple:9662683,mediumseagreen:3978097,mediumslateblue:8087790,mediumspringgreen:64154,mediumturquoise:4772300,mediumvioletred:13047173,midnightblue:1644912,mintcream:16121850,mistyrose:16770273,moccasin:16770229,navajowhite:16768685,navy:128,oldlace:16643558,olive:8421376,olivedrab:7048739,orange:16753920,orangered:16729344,orchid:14315734,palegoldenrod:15657130,palegreen:10025880,paleturquoise:11529966,palevioletred:14381203,papayawhip:16773077,peachpuff:16767673,peru:13468991,pink:16761035,plum:14524637,powderblue:11591910,purple:8388736,rebeccapurple:6697881,red:16711680,rosybrown:12357519,royalblue:4286945,saddlebrown:9127187,salmon:16416882,sandybrown:16032864,seagreen:3050327,seashell:16774638,sienna:10506797,silver:12632256,skyblue:8900331,slateblue:6970061,slategray:7372944,slategrey:7372944,snow:16775930,springgreen:65407,steelblue:4620980,tan:13808780,teal:32896,thistle:14204888,tomato:16737095,turquoise:4251856,violet:15631086,wheat:16113331,white:16777215,whitesmoke:16119285,yellow:16776960,yellowgreen:10145074},Fn={h:0,s:0,l:0},In={h:0,s:0,l:0};function Ln(e,t,n){return n<0&&(n+=1),n>1&&--n,n<1/6?e+(t-e)*6*n:n<1/2?t:n<2/3?e+(t-e)*6*(2/3-n):e}var W=class{constructor(e,t,n){return this.isColor=!0,this.r=1,this.g=1,this.b=1,this.set(e,t,n)}set(e,t,n){if(t===void 0&&n===void 0){let t=e;t&&t.isColor?this.copy(t):typeof t==`number`?this.setHex(t):typeof t==`string`&&this.setStyle(t)}else this.setRGB(e,t,n);return this}setScalar(e){return this.r=e,this.g=e,this.b=e,this}setHex(e,t=He){return e=Math.floor(e),this.r=(e>>16&255)/255,this.g=(e>>8&255)/255,this.b=(e&255)/255,Ht.colorSpaceToWorking(this,t),this}setRGB(e,t,n,r=Ht.workingColorSpace){return this.r=e,this.g=t,this.b=n,Ht.colorSpaceToWorking(this,r),this}setHSL(e,t,n,r=Ht.workingColorSpace){if(e=ft(e,1),t=z(t,0,1),n=z(n,0,1),t===0)this.r=this.g=this.b=n;else{let r=n<=.5?n*(1+t):n+t-n*t,i=2*n-r;this.r=Ln(i,r,e+1/3),this.g=Ln(i,r,e),this.b=Ln(i,r,e-1/3)}return Ht.colorSpaceToWorking(this,r),this}setStyle(e,t=He){function n(t){t!==void 0&&parseFloat(t)<1&&L(`Color: Alpha component of `+e+` will be ignored.`)}let r;if(r=/^(\w+)\(([^\)]*)\)/.exec(e)){let i,a=r[1],o=r[2];switch(a){case`rgb`:case`rgba`:if(i=/^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/.exec(o))return n(i[4]),this.setRGB(Math.min(255,parseInt(i[1],10))/255,Math.min(255,parseInt(i[2],10))/255,Math.min(255,parseInt(i[3],10))/255,t);if(i=/^\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/.exec(o))return n(i[4]),this.setRGB(Math.min(100,parseFloat(i[1]))/100,Math.min(100,parseFloat(i[2]))/100,Math.min(100,parseFloat(i[3]))/100,t);break;case`hsl`:case`hsla`:if(i=/^\s*([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*,\s*(\d+(?:\.\d+)?|\.\d+)\%\s*(?:,\s*(\d+(?:\.\d+)?|\.\d+)\s*)?$/.exec(o))return n(i[4]),this.setHSL(parseFloat(i[1])/360,parseFloat(i[2])/100,parseFloat(i[3])/100,t);break;default:L(`Color: Unknown color model `+e)}}else if(r=/^\#([A-Fa-f\d]+)$/.exec(e)){let n=r[1],i=n.length;if(i===3)return this.setRGB(parseInt(n.charAt(0),16)/15,parseInt(n.charAt(1),16)/15,parseInt(n.charAt(2),16)/15,t);if(i===6)return this.setHex(parseInt(n,16),t);L(`Color: Invalid hex color `+e)}else if(e&&e.length>0)return this.setColorName(e,t);return this}setColorName(e,t=He){let n=Pn[e.toLowerCase()];return n===void 0?L(`Color: Unknown color `+e):this.setHex(n,t),this}clone(){return new this.constructor(this.r,this.g,this.b)}copy(e){return this.r=e.r,this.g=e.g,this.b=e.b,this}copySRGBToLinear(e){return this.r=Ut(e.r),this.g=Ut(e.g),this.b=Ut(e.b),this}copyLinearToSRGB(e){return this.r=Wt(e.r),this.g=Wt(e.g),this.b=Wt(e.b),this}convertSRGBToLinear(){return this.copySRGBToLinear(this),this}convertLinearToSRGB(){return this.copyLinearToSRGB(this),this}getHex(e=He){return Ht.workingToColorSpace(Rn.copy(this),e),Math.round(z(Rn.r*255,0,255))*65536+Math.round(z(Rn.g*255,0,255))*256+Math.round(z(Rn.b*255,0,255))}getHexString(e=He){return(`000000`+this.getHex(e).toString(16)).slice(-6)}getHSL(e,t=Ht.workingColorSpace){Ht.workingToColorSpace(Rn.copy(this),t);let n=Rn.r,r=Rn.g,i=Rn.b,a=Math.max(n,r,i),o=Math.min(n,r,i),s,c,l=(o+a)/2;if(o===a)s=0,c=0;else{let e=a-o;switch(c=l<=.5?e/(a+o):e/(2-a-o),a){case n:s=(r-i)/e+(r<i?6:0);break;case r:s=(i-n)/e+2;break;case i:s=(n-r)/e+4}s/=6}return e.h=s,e.s=c,e.l=l,e}getRGB(e,t=Ht.workingColorSpace){return Ht.workingToColorSpace(Rn.copy(this),t),e.r=Rn.r,e.g=Rn.g,e.b=Rn.b,e}getStyle(e=He){Ht.workingToColorSpace(Rn.copy(this),e);let t=Rn.r,n=Rn.g,r=Rn.b;return e===`srgb`?`rgb(${Math.round(t*255)},${Math.round(n*255)},${Math.round(r*255)})`:`color(${e} ${t.toFixed(3)} ${n.toFixed(3)} ${r.toFixed(3)})`}offsetHSL(e,t,n){return this.getHSL(Fn),this.setHSL(Fn.h+e,Fn.s+t,Fn.l+n)}add(e){return this.r+=e.r,this.g+=e.g,this.b+=e.b,this}addColors(e,t){return this.r=e.r+t.r,this.g=e.g+t.g,this.b=e.b+t.b,this}addScalar(e){return this.r+=e,this.g+=e,this.b+=e,this}sub(e){return this.r=Math.max(0,this.r-e.r),this.g=Math.max(0,this.g-e.g),this.b=Math.max(0,this.b-e.b),this}multiply(e){return this.r*=e.r,this.g*=e.g,this.b*=e.b,this}multiplyScalar(e){return this.r*=e,this.g*=e,this.b*=e,this}lerp(e,t){return this.r+=(e.r-this.r)*t,this.g+=(e.g-this.g)*t,this.b+=(e.b-this.b)*t,this}lerpColors(e,t,n){return this.r=e.r+(t.r-e.r)*n,this.g=e.g+(t.g-e.g)*n,this.b=e.b+(t.b-e.b)*n,this}lerpHSL(e,t){this.getHSL(Fn),e.getHSL(In);let n=ht(Fn.h,In.h,t),r=ht(Fn.s,In.s,t),i=ht(Fn.l,In.l,t);return this.setHSL(n,r,i),this}setFromVector3(e){return this.r=e.x,this.g=e.y,this.b=e.z,this}applyMatrix3(e){let t=this.r,n=this.g,r=this.b,i=e.elements;return this.r=i[0]*t+i[3]*n+i[6]*r,this.g=i[1]*t+i[4]*n+i[7]*r,this.b=i[2]*t+i[5]*n+i[8]*r,this}equals(e){return e.r===this.r&&e.g===this.g&&e.b===this.b}fromArray(e,t=0){return this.r=e[t],this.g=e[t+1],this.b=e[t+2],this}toArray(e=[],t=0){return e[t]=this.r,e[t+1]=this.g,e[t+2]=this.b,e}fromBufferAttribute(e,t){return this.r=e.getX(t),this.g=e.getY(t),this.b=e.getZ(t),this}toJSON(){return this.getHex()}*[Symbol.iterator](){yield this.r,yield this.g,yield this.b}},Rn=new W;W.NAMES=Pn;var zn=class e{constructor(e,t=25e-5){this.isFogExp2=!0,this.name=``,this.color=new W(e),this.density=t}clone(){return new e(this.color,this.density)}toJSON(){return{type:`FogExp2`,name:this.name,color:this.color.getHex(),density:this.density}}},Bn=class extends jn{constructor(){super(),this.isScene=!0,this.type=`Scene`,this.background=null,this.environment=null,this.fog=null,this.backgroundBlurriness=0,this.backgroundIntensity=1,this.backgroundRotation=new mn,this.environmentIntensity=1,this.environmentRotation=new mn,this.overrideMaterial=null,typeof __THREE_DEVTOOLS__<`u`&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent(`observe`,{detail:this}))}copy(e,t){return super.copy(e,t),this.background=e.background===null?null:e.background.clone(),this.environment=e.environment===null?null:e.environment.clone(),this.fog=e.fog===null?null:e.fog.clone(),this.backgroundBlurriness=e.backgroundBlurriness,this.backgroundIntensity=e.backgroundIntensity,this.backgroundRotation.copy(e.backgroundRotation),this.environmentIntensity=e.environmentIntensity,this.environmentRotation.copy(e.environmentRotation),this.overrideMaterial=e.overrideMaterial===null?null:e.overrideMaterial.clone(),this.matrixAutoUpdate=e.matrixAutoUpdate,this}toJSON(e){let t=super.toJSON(e);return this.fog!==null&&(t.object.fog=this.fog.toJSON()),t.object.backgroundBlurriness=this.backgroundBlurriness,t.object.backgroundIntensity=this.backgroundIntensity,t.object.backgroundRotation=this.backgroundRotation.toArray(),t.object.environmentIntensity=this.environmentIntensity,t.object.environmentRotation=this.environmentRotation.toArray(),t}},Vn=new V,Hn=new V,Un=new V,Wn=new V,Gn=new V,Kn=new V,qn=new V,Jn=new V,Yn=new V,Xn=new V,Zn=new $t,Qn=new $t,$n=new $t,er=class e{constructor(e=new V,t=new V,n=new V){this.a=e,this.b=t,this.c=n}static getNormal(e,t,n,r){r.subVectors(n,t),Vn.subVectors(e,t),r.cross(Vn);let i=r.lengthSq();return i>0?r.multiplyScalar(1/Math.sqrt(i)):r.set(0,0,0)}static getBarycoord(e,t,n,r,i){Vn.subVectors(r,t),Hn.subVectors(n,t),Un.subVectors(e,t);let a=Vn.dot(Vn),o=Vn.dot(Hn),s=Vn.dot(Un),c=Hn.dot(Hn),l=Hn.dot(Un),u=a*c-o*o;if(u===0)return i.set(0,0,0),null;let d=1/u,f=(c*s-o*l)*d,p=(a*l-o*s)*d;return i.set(1-f-p,p,f)}static containsPoint(e,t,n,r){return this.getBarycoord(e,t,n,r,Wn)!==null&&Wn.x>=0&&Wn.y>=0&&Wn.x+Wn.y<=1}static getInterpolation(e,t,n,r,i,a,o,s){return this.getBarycoord(e,t,n,r,Wn)===null?(s.x=0,s.y=0,`z`in s&&(s.z=0),`w`in s&&(s.w=0),null):(s.setScalar(0),s.addScaledVector(i,Wn.x),s.addScaledVector(a,Wn.y),s.addScaledVector(o,Wn.z),s)}static getInterpolatedAttribute(e,t,n,r,i,a){return Zn.setScalar(0),Qn.setScalar(0),$n.setScalar(0),Zn.fromBufferAttribute(e,t),Qn.fromBufferAttribute(e,n),$n.fromBufferAttribute(e,r),a.setScalar(0),a.addScaledVector(Zn,i.x),a.addScaledVector(Qn,i.y),a.addScaledVector($n,i.z),a}static isFrontFacing(e,t,n,r){return Vn.subVectors(n,t),Hn.subVectors(e,t),Vn.cross(Hn).dot(r)<0}set(e,t,n){return this.a.copy(e),this.b.copy(t),this.c.copy(n),this}setFromPointsAndIndices(e,t,n,r){return this.a.copy(e[t]),this.b.copy(e[n]),this.c.copy(e[r]),this}setFromAttributeAndIndices(e,t,n,r){return this.a.fromBufferAttribute(e,t),this.b.fromBufferAttribute(e,n),this.c.fromBufferAttribute(e,r),this}clone(){return new this.constructor().copy(this)}copy(e){return this.a.copy(e.a),this.b.copy(e.b),this.c.copy(e.c),this}getArea(){return Vn.subVectors(this.c,this.b),Hn.subVectors(this.a,this.b),Vn.cross(Hn).length()*.5}getMidpoint(e){return e.addVectors(this.a,this.b).add(this.c).multiplyScalar(1/3)}getNormal(t){return e.getNormal(this.a,this.b,this.c,t)}getPlane(e){return e.setFromCoplanarPoints(this.a,this.b,this.c)}getBarycoord(t,n){return e.getBarycoord(t,this.a,this.b,this.c,n)}getInterpolation(t,n,r,i,a){return e.getInterpolation(t,this.a,this.b,this.c,n,r,i,a)}containsPoint(t){return e.containsPoint(t,this.a,this.b,this.c)}isFrontFacing(t){return e.isFrontFacing(this.a,this.b,this.c,t)}intersectsBox(e){return e.intersectsTriangle(this)}closestPointToPoint(e,t){let n=this.a,r=this.b,i=this.c,a,o;Gn.subVectors(r,n),Kn.subVectors(i,n),Jn.subVectors(e,n);let s=Gn.dot(Jn),c=Kn.dot(Jn);if(s<=0&&c<=0)return t.copy(n);Yn.subVectors(e,r);let l=Gn.dot(Yn),u=Kn.dot(Yn);if(l>=0&&u<=l)return t.copy(r);let d=s*u-l*c;if(d<=0&&s>=0&&l<=0&&s-l>0)return a=s/(s-l),t.copy(n).addScaledVector(Gn,a);Xn.subVectors(e,i);let f=Gn.dot(Xn),p=Kn.dot(Xn);if(p>=0&&f<=p)return t.copy(i);let m=f*c-s*p;if(m<=0&&c>=0&&p<=0)return o=c/(c-p),t.copy(n).addScaledVector(Kn,o);let h=l*p-f*u;if(h<=0&&u-l>=0&&f-p>=0)return qn.subVectors(i,r),o=(u-l)/(u-l+(f-p)),t.copy(r).addScaledVector(qn,o);let g=1/(h+m+d);return a=m*g,o=d*g,t.copy(n).addScaledVector(Gn,a).addScaledVector(Kn,o)}equals(e){return e.a.equals(this.a)&&e.b.equals(this.b)&&e.c.equals(this.c)}},tr=class{constructor(e=new V(1/0,1/0,1/0),t=new V(-1/0,-1/0,-1/0)){this.isBox3=!0,this.min=e,this.max=t}set(e,t){return this.min.copy(e),this.max.copy(t),this}setFromArray(e){this.makeEmpty();for(let t=0,n=e.length;t<n;t+=3)this.expandByPoint(rr.fromArray(e,t));return this}setFromBufferAttribute(e){this.makeEmpty();for(let t=0,n=e.count;t<n;t++)this.expandByPoint(rr.fromBufferAttribute(e,t));return this}setFromPoints(e){this.makeEmpty();for(let t=0,n=e.length;t<n;t++)this.expandByPoint(e[t]);return this}setFromCenterAndSize(e,t){let n=rr.copy(t).multiplyScalar(.5);return this.min.copy(e).sub(n),this.max.copy(e).add(n),this}setFromObject(e,t=!1){return this.makeEmpty(),this.expandByObject(e,t)}clone(){return new this.constructor().copy(this)}copy(e){return this.min.copy(e.min),this.max.copy(e.max),this}makeEmpty(){return this.min.x=this.min.y=this.min.z=1/0,this.max.x=this.max.y=this.max.z=-1/0,this}isEmpty(){return this.max.x<this.min.x||this.max.y<this.min.y||this.max.z<this.min.z}getCenter(e){return this.isEmpty()?e.set(0,0,0):e.addVectors(this.min,this.max).multiplyScalar(.5)}getSize(e){return this.isEmpty()?e.set(0,0,0):e.subVectors(this.max,this.min)}expandByPoint(e){return this.min.min(e),this.max.max(e),this}expandByVector(e){return this.min.sub(e),this.max.add(e),this}expandByScalar(e){return this.min.addScalar(-e),this.max.addScalar(e),this}expandByObject(e,t=!1){e.updateWorldMatrix(!1,!1);let n=e.geometry;if(n!==void 0){let r=n.getAttribute(`position`);if(t===!0&&r!==void 0&&e.isInstancedMesh!==!0&&e.isBatchedMesh!==!0)for(let t=0,n=r.count;t<n;t++)e.isMesh===!0?e.getVertexPosition(t,rr):rr.fromBufferAttribute(r,t),rr.applyMatrix4(e.matrixWorld),this.expandByPoint(rr);else e.boundingBox===void 0?(n.boundingBox===null&&n.computeBoundingBox(),ir.copy(n.boundingBox)):(e.boundingBox===null&&e.computeBoundingBox(),ir.copy(e.boundingBox)),ir.applyMatrix4(e.matrixWorld),this.union(ir)}let r=e.children;for(let e=0,n=r.length;e<n;e++)this.expandByObject(r[e],t);return this}containsPoint(e){return e.x>=this.min.x&&e.x<=this.max.x&&e.y>=this.min.y&&e.y<=this.max.y&&e.z>=this.min.z&&e.z<=this.max.z}containsBox(e){return this.min.x<=e.min.x&&e.max.x<=this.max.x&&this.min.y<=e.min.y&&e.max.y<=this.max.y&&this.min.z<=e.min.z&&e.max.z<=this.max.z}getParameter(e,t){return t.set((e.x-this.min.x)/(this.max.x-this.min.x),(e.y-this.min.y)/(this.max.y-this.min.y),(e.z-this.min.z)/(this.max.z-this.min.z))}intersectsBox(e){return e.max.x>=this.min.x&&e.min.x<=this.max.x&&e.max.y>=this.min.y&&e.min.y<=this.max.y&&e.max.z>=this.min.z&&e.min.z<=this.max.z}intersectsSphere(e){return this.clampPoint(e.center,rr),rr.distanceToSquared(e.center)<=e.radius*e.radius}intersectsPlane(e){let t,n;return e.normal.x>0?(t=e.normal.x*this.min.x,n=e.normal.x*this.max.x):(t=e.normal.x*this.max.x,n=e.normal.x*this.min.x),e.normal.y>0?(t+=e.normal.y*this.min.y,n+=e.normal.y*this.max.y):(t+=e.normal.y*this.max.y,n+=e.normal.y*this.min.y),e.normal.z>0?(t+=e.normal.z*this.min.z,n+=e.normal.z*this.max.z):(t+=e.normal.z*this.max.z,n+=e.normal.z*this.min.z),t<=-e.constant&&n>=-e.constant}intersectsTriangle(e){if(this.isEmpty())return!1;this.getCenter(dr),fr.subVectors(this.max,dr),ar.subVectors(e.a,dr),or.subVectors(e.b,dr),sr.subVectors(e.c,dr),cr.subVectors(or,ar),lr.subVectors(sr,or),ur.subVectors(ar,sr);let t=[0,-cr.z,cr.y,0,-lr.z,lr.y,0,-ur.z,ur.y,cr.z,0,-cr.x,lr.z,0,-lr.x,ur.z,0,-ur.x,-cr.y,cr.x,0,-lr.y,lr.x,0,-ur.y,ur.x,0];return!hr(t,ar,or,sr,fr)||(t=[1,0,0,0,1,0,0,0,1],!hr(t,ar,or,sr,fr))?!1:(pr.crossVectors(cr,lr),t=[pr.x,pr.y,pr.z],hr(t,ar,or,sr,fr))}clampPoint(e,t){return t.copy(e).clamp(this.min,this.max)}distanceToPoint(e){return this.clampPoint(e,rr).distanceTo(e)}getBoundingSphere(e){return this.isEmpty()?e.makeEmpty():(this.getCenter(e.center),e.radius=this.getSize(rr).length()*.5),e}intersect(e){return this.min.max(e.min),this.max.min(e.max),this.isEmpty()&&this.makeEmpty(),this}union(e){return this.min.min(e.min),this.max.max(e.max),this}applyMatrix4(e){return this.isEmpty()||(nr[0].set(this.min.x,this.min.y,this.min.z).applyMatrix4(e),nr[1].set(this.min.x,this.min.y,this.max.z).applyMatrix4(e),nr[2].set(this.min.x,this.max.y,this.min.z).applyMatrix4(e),nr[3].set(this.min.x,this.max.y,this.max.z).applyMatrix4(e),nr[4].set(this.max.x,this.min.y,this.min.z).applyMatrix4(e),nr[5].set(this.max.x,this.min.y,this.max.z).applyMatrix4(e),nr[6].set(this.max.x,this.max.y,this.min.z).applyMatrix4(e),nr[7].set(this.max.x,this.max.y,this.max.z).applyMatrix4(e),this.setFromPoints(nr)),this}translate(e){return this.min.add(e),this.max.add(e),this}equals(e){return e.min.equals(this.min)&&e.max.equals(this.max)}toJSON(){return{min:this.min.toArray(),max:this.max.toArray()}}fromJSON(e){return this.min.fromArray(e.min),this.max.fromArray(e.max),this}},nr=[new V,new V,new V,new V,new V,new V,new V,new V],rr=new V,ir=new tr,ar=new V,or=new V,sr=new V,cr=new V,lr=new V,ur=new V,dr=new V,fr=new V,pr=new V,mr=new V;function hr(e,t,n,r,i){for(let a=0,o=e.length-3;a<=o;a+=3){mr.fromArray(e,a);let o=i.x*Math.abs(mr.x)+i.y*Math.abs(mr.y)+i.z*Math.abs(mr.z),s=t.dot(mr),c=n.dot(mr),l=r.dot(mr);if(Math.max(-Math.max(s,c,l),Math.min(s,c,l))>o)return!1}return!0}var gr=_r();function _r(){let e=new ArrayBuffer(4),t=new Float32Array(e),n=new Uint32Array(e),r=new Uint32Array(512),i=new Uint32Array(512);for(let e=0;e<256;++e){let t=e-127;t<-27?(r[e]=0,r[e|256]=32768,i[e]=24,i[e|256]=24):t<-14?(r[e]=1024>>-t-14,r[e|256]=1024>>-t-14|32768,i[e]=-t-1,i[e|256]=-t-1):t<=15?(r[e]=t+15<<10,r[e|256]=t+15<<10|32768,i[e]=13,i[e|256]=13):t<128?(r[e]=31744,r[e|256]=64512,i[e]=24,i[e|256]=24):(r[e]=31744,r[e|256]=64512,i[e]=13,i[e|256]=13)}let a=new Uint32Array(2048),o=new Uint32Array(64),s=new Uint32Array(64);for(let e=1;e<1024;++e){let t=e<<13,n=0;for(;!(t&8388608);)t<<=1,n-=8388608;t&=-8388609,n+=947912704,a[e]=t|n}for(let e=1024;e<2048;++e)a[e]=939524096+(e-1024<<13);for(let e=1;e<31;++e)o[e]=e<<23;o[31]=1199570944,o[32]=2147483648;for(let e=33;e<63;++e)o[e]=2147483648+(e-32<<23);o[63]=3347054592;for(let e=1;e<64;++e)e!==32&&(s[e]=1024);return{floatView:t,uint32View:n,baseTable:r,shiftTable:i,mantissaTable:a,exponentTable:o,offsetTable:s}}function vr(e){Math.abs(e)>65504&&L(`DataUtils.toHalfFloat(): Value out of range.`),e=z(e,-65504,65504),gr.floatView[0]=e;let t=gr.uint32View[0],n=t>>23&511;return gr.baseTable[n]+((t&8388607)>>gr.shiftTable[n])}function yr(e){let t=e>>10;return gr.uint32View[0]=gr.mantissaTable[gr.offsetTable[t]+(e&1023)]+gr.exponentTable[t],gr.floatView[0]}var br=class{static toHalfFloat(e){return vr(e)}static fromHalfFloat(e){return yr(e)}},xr=new V,Sr=new B,Cr=0,G=class extends ot{constructor(e,t,n=!1){if(super(),Array.isArray(e))throw TypeError(`THREE.BufferAttribute: array should be a Typed Array.`);this.isBufferAttribute=!0,Object.defineProperty(this,"id",{value:Cr++}),this.name=``,this.array=e,this.itemSize=t,this.count=e===void 0?0:e.length/t,this.normalized=n,this.usage=qe,this.updateRanges=[],this.gpuType=g,this.version=0,this._normalizationScale=e===void 0?void 0:At(e)}onUploadCallback(){}set needsUpdate(e){e===!0&&this.version++}setUsage(e){return this.usage=e,this}addUpdateRange(e,t){this.updateRanges.push({start:e,count:t})}clearUpdateRanges(){this.updateRanges.length=0}copy(e){return this.name=e.name,this.array=new e.array.constructor(e.array),this.itemSize=e.itemSize,this.count=e.count,this.normalized=e.normalized,this.usage=e.usage,this.gpuType=e.gpuType,this._normalizationScale=e._normalizationScale,this}copyAt(e,t,n){e*=this.itemSize,n*=t.itemSize;for(let r=0,i=this.itemSize;r<i;r++)this.array[e+r]=t.array[n+r];return this}copyArray(e){return this.array.set(e),this}applyMatrix3(e){if(this.itemSize===2)for(let t=0,n=this.count;t<n;t++)Sr.fromBufferAttribute(this,t),Sr.applyMatrix3(e),this.setXY(t,Sr.x,Sr.y);else if(this.itemSize===3)for(let t=0,n=this.count;t<n;t++)xr.fromBufferAttribute(this,t),xr.applyMatrix3(e),this.setXYZ(t,xr.x,xr.y,xr.z);return this}applyMatrix4(e){for(let t=0,n=this.count;t<n;t++)xr.fromBufferAttribute(this,t),xr.applyMatrix4(e),this.setXYZ(t,xr.x,xr.y,xr.z);return this}applyNormalMatrix(e){for(let t=0,n=this.count;t<n;t++)xr.fromBufferAttribute(this,t),xr.applyNormalMatrix(e),this.setXYZ(t,xr.x,xr.y,xr.z);return this}transformDirection(e){for(let t=0,n=this.count;t<n;t++)xr.fromBufferAttribute(this,t),xr.transformDirection(e),this.setXYZ(t,xr.x,xr.y,xr.z);return this}set(e,t=0){return this.array.set(e,t),this}getComponent(e,t){let n=this.array[e*this.itemSize+t];return this.normalized&&(n=this._denormalize(n)),n}setComponent(e,t,n){return this.normalized&&(n=this._normalize(n)),this.array[e*this.itemSize+t]=n,this}getX(e){let t=this.array[e*this.itemSize];return this.normalized&&(t=this._denormalize(t)),t}setX(e,t){return this.normalized&&(t=this._normalize(t)),this.array[e*this.itemSize]=t,this}getY(e){let t=this.array[e*this.itemSize+1];return this.normalized&&(t=this._denormalize(t)),t}setY(e,t){return this.normalized&&(t=this._normalize(t)),this.array[e*this.itemSize+1]=t,this}getZ(e){let t=this.array[e*this.itemSize+2];return this.normalized&&(t=this._denormalize(t)),t}setZ(e,t){return this.normalized&&(t=this._normalize(t)),this.array[e*this.itemSize+2]=t,this}getW(e){let t=this.array[e*this.itemSize+3];return this.normalized&&(t=this._denormalize(t)),t}setW(e,t){return this.normalized&&(t=this._normalize(t)),this.array[e*this.itemSize+3]=t,this}setXY(e,t,n){return e*=this.itemSize,this.normalized&&(t=this._normalize(t),n=this._normalize(n)),this.array[e+0]=t,this.array[e+1]=n,this}setXYZ(e,t,n,r){return e*=this.itemSize,this.normalized&&(t=this._normalize(t),n=this._normalize(n),r=this._normalize(r)),this.array[e+0]=t,this.array[e+1]=n,this.array[e+2]=r,this}setXYZW(e,t,n,r,i){return e*=this.itemSize,this.normalized&&(t=this._normalize(t),n=this._normalize(n),r=this._normalize(r),i=this._normalize(i)),this.array[e+0]=t,this.array[e+1]=n,this.array[e+2]=r,this.array[e+3]=i,this}onUpload(e){return this.onUploadCallback=e,this}clone(){return new this.constructor(this.array,this.itemSize).copy(this)}toJSON(){let e={itemSize:this.itemSize,type:this.array.constructor.name,array:Array.from(this.array),normalized:this.normalized};return e.name=this.name,e.usage=this.usage,e.gpuType=this.gpuType,e}dispose(){this.dispatchEvent({type:`dispose`})}_denormalize(e){let t=this._normalizationScale;return t===void 0?jt(e,this.array):Math.max(e/t,-1)}_normalize(e){let t=this._normalizationScale;return t===void 0?Mt(e,this.array):Math.round(e*t)}},wr=class extends G{constructor(e,t,n){super(new Uint16Array(e),t,n)}},Tr=class extends G{constructor(e,t,n){super(new Uint32Array(e),t,n)}},K=class extends G{constructor(e,t,n){super(new Float32Array(e),t,n)}},Er=new tr,Dr=new V,Or=new V,kr=class{constructor(e=new V,t=-1){this.isSphere=!0,this.center=e,this.radius=t}set(e,t){return this.center.copy(e),this.radius=t,this}setFromPoints(e,t){let n=this.center;t===void 0?Er.setFromPoints(e).getCenter(n):n.copy(t);let r=0;for(let t=0,i=e.length;t<i;t++)r=Math.max(r,n.distanceToSquared(e[t]));return this.radius=Math.sqrt(r),this}copy(e){return this.center.copy(e.center),this.radius=e.radius,this}isEmpty(){return this.radius<0}makeEmpty(){return this.center.set(0,0,0),this.radius=-1,this}containsPoint(e){return e.distanceToSquared(this.center)<=this.radius*this.radius}distanceToPoint(e){return e.distanceTo(this.center)-this.radius}intersectsSphere(e){let t=this.radius+e.radius;return e.center.distanceToSquared(this.center)<=t*t}intersectsBox(e){return e.intersectsSphere(this)}intersectsPlane(e){return Math.abs(e.distanceToPoint(this.center))<=this.radius}clampPoint(e,t){let n=this.center.distanceToSquared(e);return t.copy(e),n>this.radius*this.radius&&(t.sub(this.center).normalize(),t.multiplyScalar(this.radius).add(this.center)),t}getBoundingBox(e){return this.isEmpty()?(e.makeEmpty(),e):(e.set(this.center,this.center),e.expandByScalar(this.radius),e)}applyMatrix4(e){return this.center.applyMatrix4(e),this.radius*=e.getMaxScaleOnAxis(),this}translate(e){return this.center.add(e),this}expandByPoint(e){if(this.isEmpty())return this.center.copy(e),this.radius=0,this;Dr.subVectors(e,this.center);let t=Dr.lengthSq();if(t>this.radius*this.radius){let e=Math.sqrt(t),n=(e-this.radius)*.5;this.center.addScaledVector(Dr,n/e),this.radius+=n}return this}union(e){return e.isEmpty()?this:this.isEmpty()?(this.copy(e),this):(this.center.equals(e.center)===!0?this.radius=Math.max(this.radius,e.radius):(Or.subVectors(e.center,this.center).setLength(e.radius),this.expandByPoint(Dr.copy(e.center).add(Or)),this.expandByPoint(Dr.copy(e.center).sub(Or))),this)}equals(e){return e.center.equals(this.center)&&e.radius===this.radius}clone(){return new this.constructor().copy(this)}toJSON(){return{radius:this.radius,center:this.center.toArray()}}fromJSON(e){return this.radius=e.radius,this.center.fromArray(e.center),this}},Ar=0,jr=new H,Mr=new jn,Nr=new V,Pr=new tr,Fr=new tr,Ir=new V,Lr=class e extends ot{constructor(){super(),this.isBufferGeometry=!0,Object.defineProperty(this,"id",{value:Ar++}),this.uuid=dt(),this.name=``,this.type=`BufferGeometry`,this.index=null,this.indirect=null,this.indirectOffset=0,this.attributes={},this.morphAttributes={},this.morphTargetsRelative=!1,this.groups=[],this.boundingBox=null,this.boundingSphere=null,this.drawRange={start:0,count:1/0},this.userData={},this._transformed=!1}getIndex(){return this.index}setIndex(e){return this.index=Array.isArray(e)?new(Xe(e)?Tr:wr)(e,1):e,this}setIndirect(e,t=0){return this.indirect=e,this.indirectOffset=t,this}getIndirect(){return this.indirect}getAttribute(e){return this.attributes[e]}setAttribute(e,t){return this.attributes[e]=t,this}deleteAttribute(e){return delete this.attributes[e],this}hasAttribute(e){return this.attributes[e]!==void 0}addGroup(e,t,n=0){this.groups.push({start:e,count:t,materialIndex:n})}clearGroups(){this.groups=[]}setDrawRange(e,t){this.drawRange.start=e,this.drawRange.count=t}applyMatrix4(e){let t=this.attributes.position;t!==void 0&&(t.applyMatrix4(e),t.needsUpdate=!0);let n=this.attributes.normal;if(n!==void 0){let t=new Lt().getNormalMatrix(e);n.applyNormalMatrix(t),n.needsUpdate=!0}let r=this.attributes.tangent;return r!==void 0&&(r.transformDirection(e),r.needsUpdate=!0),this.boundingBox!==null&&this.computeBoundingBox(),this.boundingSphere!==null&&this.computeBoundingSphere(),this._transformed=!0,this}applyQuaternion(e){return jr.makeRotationFromQuaternion(e),this.applyMatrix4(jr),this}rotateX(e){return jr.makeRotationX(e),this.applyMatrix4(jr),this}rotateY(e){return jr.makeRotationY(e),this.applyMatrix4(jr),this}rotateZ(e){return jr.makeRotationZ(e),this.applyMatrix4(jr),this}translate(e,t,n){return jr.makeTranslation(e,t,n),this.applyMatrix4(jr),this}scale(e,t,n){return jr.makeScale(e,t,n),this.applyMatrix4(jr),this}lookAt(e){return Mr.lookAt(e),Mr.updateMatrix(),this.applyMatrix4(Mr.matrix),this}center(){return this.computeBoundingBox(),this.boundingBox.getCenter(Nr).negate(),this.translate(Nr.x,Nr.y,Nr.z),this}setFromPoints(e){let t=this.getAttribute(`position`);if(t===void 0){let t=[];for(let n=0,r=e.length;n<r;n++){let r=e[n];t.push(r.x,r.y,r.z||0)}this.setAttribute(`position`,new K(t,3))}else{let n=Math.min(e.length,t.count);for(let r=0;r<n;r++){let n=e[r];t.setXYZ(r,n.x,n.y,n.z||0)}e.length>t.count&&L(`BufferGeometry: Buffer size too small for points data. Use .dispose() and create a new geometry.`),t.needsUpdate=!0}return this}computeBoundingBox(){this.boundingBox===null&&(this.boundingBox=new tr);let e=this.attributes.position,t=this.morphAttributes.position;if(e&&e.isGLBufferAttribute)R(`BufferGeometry.computeBoundingBox(): GLBufferAttribute requires a manual bounding box.`,this),this.boundingBox.set(new V(-1/0,-1/0,-1/0),new V(1/0,1/0,1/0));else{if(e!==void 0){if(this.boundingBox.setFromBufferAttribute(e),t)for(let e=0,n=t.length;e<n;e++){let n=t[e];Pr.setFromBufferAttribute(n),this.morphTargetsRelative?(Ir.addVectors(this.boundingBox.min,Pr.min),this.boundingBox.expandByPoint(Ir),Ir.addVectors(this.boundingBox.max,Pr.max),this.boundingBox.expandByPoint(Ir)):(this.boundingBox.expandByPoint(Pr.min),this.boundingBox.expandByPoint(Pr.max))}}else this.boundingBox.makeEmpty();(isNaN(this.boundingBox.min.x)||isNaN(this.boundingBox.min.y)||isNaN(this.boundingBox.min.z))&&R(`BufferGeometry.computeBoundingBox(): Computed min/max have NaN values. The "position" attribute is likely to have NaN values.`,this)}}computeBoundingSphere(){this.boundingSphere===null&&(this.boundingSphere=new kr);let e=this.attributes.position,t=this.morphAttributes.position;if(e&&e.isGLBufferAttribute)R(`BufferGeometry.computeBoundingSphere(): GLBufferAttribute requires a manual bounding sphere.`,this),this.boundingSphere.set(new V,1/0);else if(e){let n=this.boundingSphere.center;if(Pr.setFromBufferAttribute(e),t)for(let e=0,n=t.length;e<n;e++){let n=t[e];Fr.setFromBufferAttribute(n),this.morphTargetsRelative?(Ir.addVectors(Pr.min,Fr.min),Pr.expandByPoint(Ir),Ir.addVectors(Pr.max,Fr.max),Pr.expandByPoint(Ir)):(Pr.expandByPoint(Fr.min),Pr.expandByPoint(Fr.max))}Pr.getCenter(n);let r=0;for(let t=0,i=e.count;t<i;t++)Ir.fromBufferAttribute(e,t),r=Math.max(r,n.distanceToSquared(Ir));if(t)for(let i=0,a=t.length;i<a;i++){let a=t[i],o=this.morphTargetsRelative;for(let t=0,i=a.count;t<i;t++)Ir.fromBufferAttribute(a,t),o&&(Nr.fromBufferAttribute(e,t),Ir.add(Nr)),r=Math.max(r,n.distanceToSquared(Ir))}this.boundingSphere.radius=Math.sqrt(r),isNaN(this.boundingSphere.radius)&&R(`BufferGeometry.computeBoundingSphere(): Computed radius is NaN. The "position" attribute is likely to have NaN values.`,this)}}computeTangents(){let e=this.index,t=this.attributes;if(e===null||t.position===void 0||t.normal===void 0||t.uv===void 0){R(`BufferGeometry: .computeTangents() failed. Missing required attributes (index, position, normal or uv)`);return}let n=t.position,r=t.normal,i=t.uv,a=this.getAttribute(`tangent`);(a===void 0||a.count!==n.count)&&(a=new G(new Float32Array(4*n.count),4),this.setAttribute(`tangent`,a));let o=[],s=[],c=new Uint8Array(n.count);for(let e=0;e<n.count;e++)o[e]=new V,s[e]=new V;let l=new V,u=new V,d=new V,f=new B,p=new B,m=new B,h=new V,g=new V;function _(e,t,r){c[e]=c[t]=c[r]=1,l.fromBufferAttribute(n,e),u.fromBufferAttribute(n,t),d.fromBufferAttribute(n,r),f.fromBufferAttribute(i,e),p.fromBufferAttribute(i,t),m.fromBufferAttribute(i,r),u.sub(l),d.sub(l),p.sub(f),m.sub(f);let a=1/(p.x*m.y-m.x*p.y);isFinite(a)&&(h.copy(u).multiplyScalar(m.y).addScaledVector(d,-p.y).multiplyScalar(a),g.copy(d).multiplyScalar(p.x).addScaledVector(u,-m.x).multiplyScalar(a),o[e].add(h),o[t].add(h),o[r].add(h),s[e].add(g),s[t].add(g),s[r].add(g))}let v=this.groups;v.length===0&&(v=[{start:0,count:e.count}]);for(let t=0,n=v.length;t<n;++t){let n=v[t],r=n.start,i=n.count;for(let t=r,n=r+i;t<n;t+=3)_(e.getX(t+0),e.getX(t+1),e.getX(t+2))}let y=new V,b=new V,x=new V,S=new V;function C(e){x.fromBufferAttribute(r,e),S.copy(x);let t=o[e];y.copy(t),y.sub(x.multiplyScalar(x.dot(t))).normalize(),b.crossVectors(S,t);let n=b.dot(s[e])<0?-1:1;a.setXYZW(e,y.x,y.y,y.z,n)}for(let e=0,t=n.count;e<t;++e)c[e]&&C(e);this._transformed=!0}computeVertexNormals(){let e=this.index,t=this.getAttribute(`position`);if(t!==void 0){let n=this.getAttribute(`normal`);if(n===void 0||n.count!==t.count)n=new G(new Float32Array(t.count*3),3),this.setAttribute(`normal`,n);else for(let e=0,t=n.count;e<t;e++)n.setXYZ(e,0,0,0);let r=new V,i=new V,a=new V,o=new V,s=new V,c=new V,l=new V,u=new V;if(e)for(let d=0,f=e.count;d<f;d+=3){let f=e.getX(d+0),p=e.getX(d+1),m=e.getX(d+2);r.fromBufferAttribute(t,f),i.fromBufferAttribute(t,p),a.fromBufferAttribute(t,m),l.subVectors(a,i),u.subVectors(r,i),l.cross(u),o.fromBufferAttribute(n,f),s.fromBufferAttribute(n,p),c.fromBufferAttribute(n,m),o.add(l),s.add(l),c.add(l),n.setXYZ(f,o.x,o.y,o.z),n.setXYZ(p,s.x,s.y,s.z),n.setXYZ(m,c.x,c.y,c.z)}else for(let e=0,o=t.count;e<o;e+=3)r.fromBufferAttribute(t,e+0),i.fromBufferAttribute(t,e+1),a.fromBufferAttribute(t,e+2),l.subVectors(a,i),u.subVectors(r,i),l.cross(u),n.setXYZ(e+0,l.x,l.y,l.z),n.setXYZ(e+1,l.x,l.y,l.z),n.setXYZ(e+2,l.x,l.y,l.z);this.normalizeNormals(),n.needsUpdate=!0}}normalizeNormals(){let e=this.attributes.normal;for(let t=0,n=e.count;t<n;t++)Ir.fromBufferAttribute(e,t),Ir.normalize(),e.setXYZ(t,Ir.x,Ir.y,Ir.z)}toNonIndexed(){function t(e,t){let n=e.array,r=e.itemSize,i=e.normalized,a=new n.constructor(t.length*r),o=0,s=0;for(let i=0,c=t.length;i<c;i++){o=e.isInterleavedBufferAttribute?t[i]*e.data.stride+e.offset:t[i]*r;for(let e=0;e<r;e++)a[s++]=n[o++]}return new G(a,r,i)}if(this.index===null)return L(`BufferGeometry.toNonIndexed(): BufferGeometry is already non-indexed.`),this;let n=new e,r=this.index.array,i=this.attributes;for(let e in i){let a=i[e],o=t(a,r);n.setAttribute(e,o)}let a=this.morphAttributes;for(let e in a){let i=[],o=a[e];for(let e=0,n=o.length;e<n;e++){let n=o[e],a=t(n,r);i.push(a)}n.morphAttributes[e]=i}n.morphTargetsRelative=this.morphTargetsRelative;let o=this.groups;for(let e=0,t=o.length;e<t;e++){let t=o[e];n.addGroup(t.start,t.count,t.materialIndex)}return n}toJSON(){let e={metadata:{version:4.7,type:`BufferGeometry`,generator:`BufferGeometry.toJSON`}};if(e.uuid=this.uuid,e.type=this.parameters!==void 0&&this._transformed===!0?`BufferGeometry`:this.type,e.name=this.name,Object.keys(this.userData).length>0&&(e.userData=this.userData),this.parameters!==void 0&&this._transformed!==!0){let t=this.parameters;for(let n in t)t[n]!==void 0&&(e[n]=t[n]);return e}e.data={attributes:{}};let t=this.index;t!==null&&(e.data.index={type:t.array.constructor.name,array:Array.prototype.slice.call(t.array)});let n=this.attributes;for(let t in n){let r=n[t];e.data.attributes[t]=r.toJSON(e.data)}let r={},i=!1;for(let t in this.morphAttributes){let n=this.morphAttributes[t],a=[];for(let t=0,r=n.length;t<r;t++){let r=n[t];a.push(r.toJSON(e.data))}a.length>0&&(r[t]=a,i=!0)}i&&(e.data.morphAttributes=r,e.data.morphTargetsRelative=this.morphTargetsRelative);let a=this.groups;a.length>0&&(e.data.groups=JSON.parse(JSON.stringify(a)));let o=this.boundingSphere;return o!==null&&(e.data.boundingSphere=o.toJSON()),e}clone(){return new this.constructor().copy(this)}copy(e){this.index=null,this.attributes={},this.morphAttributes={},this.groups=[],this.boundingBox=null,this.boundingSphere=null;let t={};this.name=e.name;let n=e.index;n!==null&&this.setIndex(n.clone());let r=e.attributes;for(let e in r){let n=r[e];this.setAttribute(e,n.clone(t))}let i=e.morphAttributes;for(let e in i){let n=[],r=i[e];for(let e=0,i=r.length;e<i;e++)n.push(r[e].clone(t));this.morphAttributes[e]=n}this.morphTargetsRelative=e.morphTargetsRelative;let a=e.groups;for(let e=0,t=a.length;e<t;e++){let t=a[e];this.addGroup(t.start,t.count,t.materialIndex)}let o=e.boundingBox;o!==null&&(this.boundingBox=o.clone());let s=e.boundingSphere;return s!==null&&(this.boundingSphere=s.clone()),this.drawRange.start=e.drawRange.start,this.drawRange.count=e.drawRange.count,this.userData=e.userData,this._transformed=e._transformed,this}dispose(){this.dispatchEvent({type:`dispose`})}},Rr=class{constructor(e,t){this.isInterleavedBuffer=!0,this.array=e,this.stride=t,this.count=e===void 0?0:e.length/t,this.usage=qe,this.updateRanges=[],this.version=0,this.uuid=dt()}onUploadCallback(){}set needsUpdate(e){e===!0&&this.version++}setUsage(e){return this.usage=e,this}addUpdateRange(e,t){this.updateRanges.push({start:e,count:t})}clearUpdateRanges(){this.updateRanges.length=0}copy(e){return this.array=new e.array.constructor(e.array),this.count=e.count,this.stride=e.stride,this.usage=e.usage,this}copyAt(e,t,n){e*=this.stride,n*=t.stride;for(let r=0,i=this.stride;r<i;r++)this.array[e+r]=t.array[n+r];return this}set(e,t=0){return this.array.set(e,t),this}clone(e){e.arrayBuffers===void 0&&(e.arrayBuffers={});let t=zr(this.array);e.arrayBuffers[t]===void 0&&(e.arrayBuffers[t]=this.array.slice(0).buffer);let n=new this.array.constructor(e.arrayBuffers[t]),r=new this.constructor(n,this.stride);return r.setUsage(this.usage),r}onUpload(e){return this.onUploadCallback=e,this}toJSON(e){e.arrayBuffers===void 0&&(e.arrayBuffers={});let t=zr(this.array);e.arrayBuffers[t]===void 0&&(e.arrayBuffers[t]=Array.from(new Uint32Array(this.array.slice(0).buffer)));let n={uuid:this.uuid,buffer:t,type:this.array.constructor.name,stride:this.stride};return n.usage=this.usage,n}};function zr(e){return e.buffer._uuid===void 0&&(e.buffer._uuid=dt()),e.byteOffset===0&&e.byteLength===e.buffer.byteLength?e.buffer._uuid:e.buffer._uuid+`:`+e.byteOffset+`:`+e.byteLength}var Br=new V,Vr=class e{constructor(e,t,n,r=!1){this.isInterleavedBufferAttribute=!0,this.name=``,this.data=e,this.itemSize=t,this.offset=n,this.normalized=r,this._normalizationScale=e===void 0?void 0:At(e.array)}get count(){return this.data.count}get array(){return this.data.array}set needsUpdate(e){this.data.needsUpdate=e}applyMatrix4(e){for(let t=0,n=this.data.count;t<n;t++)Br.fromBufferAttribute(this,t),Br.applyMatrix4(e),this.setXYZ(t,Br.x,Br.y,Br.z);return this}applyNormalMatrix(e){for(let t=0,n=this.count;t<n;t++)Br.fromBufferAttribute(this,t),Br.applyNormalMatrix(e),this.setXYZ(t,Br.x,Br.y,Br.z);return this}transformDirection(e){for(let t=0,n=this.count;t<n;t++)Br.fromBufferAttribute(this,t),Br.transformDirection(e),this.setXYZ(t,Br.x,Br.y,Br.z);return this}getComponent(e,t){let n=this.array[e*this.data.stride+this.offset+t];return this.normalized&&(n=this._denormalize(n)),n}setComponent(e,t,n){return this.normalized&&(n=this._normalize(n)),this.data.array[e*this.data.stride+this.offset+t]=n,this}setX(e,t){return this.normalized&&(t=this._normalize(t)),this.data.array[e*this.data.stride+this.offset]=t,this}setY(e,t){return this.normalized&&(t=this._normalize(t)),this.data.array[e*this.data.stride+this.offset+1]=t,this}setZ(e,t){return this.normalized&&(t=this._normalize(t)),this.data.array[e*this.data.stride+this.offset+2]=t,this}setW(e,t){return this.normalized&&(t=this._normalize(t)),this.data.array[e*this.data.stride+this.offset+3]=t,this}getX(e){let t=this.data.array[e*this.data.stride+this.offset];return this.normalized&&(t=this._denormalize(t)),t}getY(e){let t=this.data.array[e*this.data.stride+this.offset+1];return this.normalized&&(t=this._denormalize(t)),t}getZ(e){let t=this.data.array[e*this.data.stride+this.offset+2];return this.normalized&&(t=this._denormalize(t)),t}getW(e){let t=this.data.array[e*this.data.stride+this.offset+3];return this.normalized&&(t=this._denormalize(t)),t}setXY(e,t,n){return e=e*this.data.stride+this.offset,this.normalized&&(t=this._normalize(t),n=this._normalize(n)),this.data.array[e+0]=t,this.data.array[e+1]=n,this}setXYZ(e,t,n,r){return e=e*this.data.stride+this.offset,this.normalized&&(t=this._normalize(t),n=this._normalize(n),r=this._normalize(r)),this.data.array[e+0]=t,this.data.array[e+1]=n,this.data.array[e+2]=r,this}setXYZW(e,t,n,r,i){return e=e*this.data.stride+this.offset,this.normalized&&(t=this._normalize(t),n=this._normalize(n),r=this._normalize(r),i=this._normalize(i)),this.data.array[e+0]=t,this.data.array[e+1]=n,this.data.array[e+2]=r,this.data.array[e+3]=i,this}clone(t){if(t===void 0){tt(`InterleavedBufferAttribute.clone(): Cloning an interleaved buffer attribute will de-interleave buffer data.`);let e=[];for(let t=0;t<this.count;t++){let n=t*this.data.stride+this.offset;for(let t=0;t<this.itemSize;t++)e.push(this.data.array[n+t])}return new G(new this.array.constructor(e),this.itemSize,this.normalized)}return t.interleavedBuffers===void 0&&(t.interleavedBuffers={}),t.interleavedBuffers[this.data.uuid]===void 0&&(t.interleavedBuffers[this.data.uuid]=this.data.clone(t)),new e(t.interleavedBuffers[this.data.uuid],this.itemSize,this.offset,this.normalized)}toJSON(e){if(e===void 0){tt(`InterleavedBufferAttribute.toJSON(): Serializing an interleaved buffer attribute will de-interleave buffer data.`);let e=[];for(let t=0;t<this.count;t++){let n=t*this.data.stride+this.offset;for(let t=0;t<this.itemSize;t++)e.push(this.data.array[n+t])}return{itemSize:this.itemSize,type:this.array.constructor.name,array:e,normalized:this.normalized}}return e.interleavedBuffers===void 0&&(e.interleavedBuffers={}),e.interleavedBuffers[this.data.uuid]===void 0&&(e.interleavedBuffers[this.data.uuid]=this.data.toJSON(e)),{isInterleavedBufferAttribute:!0,itemSize:this.itemSize,data:this.data.uuid,offset:this.offset,normalized:this.normalized}}_denormalize(e){let t=this._normalizationScale;return t===void 0?jt(e,this.data.array):Math.max(e/t,-1)}_normalize(e){let t=this._normalizationScale;return t===void 0?Mt(e,this.data.array):Math.round(e*t)}},Hr=new V,Ur=new V,Wr=new Lt,Gr=class{constructor(e=new V(1,0,0),t=0){this.isPlane=!0,this.normal=e,this.constant=t}set(e,t){return this.normal.copy(e),this.constant=t,this}setComponents(e,t,n,r){return this.normal.set(e,t,n),this.constant=r,this}setFromNormalAndCoplanarPoint(e,t){return this.normal.copy(e),this.constant=-t.dot(this.normal),this}setFromCoplanarPoints(e,t,n){let r=Hr.subVectors(n,t).cross(Ur.subVectors(e,t)).normalize();return this.setFromNormalAndCoplanarPoint(r,e),this}copy(e){return this.normal.copy(e.normal),this.constant=e.constant,this}normalize(){let e=1/this.normal.length();return this.normal.multiplyScalar(e),this.constant*=e,this}negate(){return this.constant*=-1,this.normal.negate(),this}distanceToPoint(e){return this.normal.dot(e)+this.constant}distanceToSphere(e){return this.distanceToPoint(e.center)-e.radius}projectPoint(e,t){return t.copy(e).addScaledVector(this.normal,-this.distanceToPoint(e))}intersectLine(e,t,n=!0){let r=e.delta(Hr),i=this.normal.dot(r);if(i===0)return this.distanceToPoint(e.start)===0?t.copy(e.start):null;let a=-(e.start.dot(this.normal)+this.constant)/i;return n===!0&&(a<0||a>1)?null:t.copy(e.start).addScaledVector(r,a)}intersectsLine(e){let t=this.distanceToPoint(e.start),n=this.distanceToPoint(e.end);return t<0&&n>0||n<0&&t>0}intersectsBox(e){return e.intersectsPlane(this)}intersectsSphere(e){return e.intersectsPlane(this)}coplanarPoint(e){return e.copy(this.normal).multiplyScalar(-this.constant)}applyMatrix4(e,t){let n=t||Wr.getNormalMatrix(e),r=this.coplanarPoint(Hr).applyMatrix4(e),i=this.normal.applyMatrix3(n).normalize();return this.constant=-r.dot(i),this}translate(e){return this.constant-=e.dot(this.normal),this}equals(e){return e.normal.equals(this.normal)&&e.constant===this.constant}clone(){return new this.constructor().copy(this)}toJSON(){return{normal:this.normal.toArray(),constant:this.constant}}fromJSON(e){return this.normal.fromArray(e.normal),this.constant=e.constant,this}},Kr=0,qr=class extends ot{constructor(){super(),this.isMaterial=!0,Object.defineProperty(this,"id",{value:Kr++}),this.uuid=dt(),this.name=``,this.type=`Material`,this.blending=1,this.side=0,this.vertexColors=!1,this.opacity=1,this.transparent=!1,this.alphaHash=!1,this.blendSrc=204,this.blendDst=205,this.blendEquation=100,this.blendSrcAlpha=null,this.blendDstAlpha=null,this.blendEquationAlpha=null,this.blendColor=new W(0,0,0),this.blendAlpha=0,this.depthFunc=3,this.depthTest=!0,this.depthWrite=!0,this.stencilWriteMask=255,this.stencilFunc=519,this.stencilRef=0,this.stencilFuncMask=255,this.stencilFail=Ke,this.stencilZFail=Ke,this.stencilZPass=Ke,this.stencilWrite=!1,this.clippingPlanes=null,this.clipIntersection=!1,this.clipShadows=!1,this.shadowSide=null,this.colorWrite=!0,this.precision=null,this.polygonOffset=!1,this.polygonOffsetFactor=0,this.polygonOffsetUnits=0,this.dithering=!1,this.alphaToCoverage=!1,this.premultipliedAlpha=!1,this.forceSinglePass=!1,this.allowOverride=!0,this.visible=!0,this.toneMapped=!0,this.userData={},this.version=0,this._alphaTest=0}get alphaTest(){return this._alphaTest}set alphaTest(e){this._alphaTest>0!=e>0&&this.version++,this._alphaTest=e}onBeforeRender(){}onBeforeCompile(){}customProgramCacheKey(){return this.onBeforeCompile.toString()}setValues(e){if(e!==void 0)for(let t in e){let n=e[t];if(n===void 0){L(`Material: parameter '${t}' has value of undefined.`);continue}let r=this[t];r===void 0?L(`Material: '${t}' is not a property of THREE.${this.type}.`):r&&r.isColor?r.set(n):r&&r.isVector2&&n&&n.isVector2||r&&r.isEuler&&n&&n.isEuler||r&&r.isVector3&&n&&n.isVector3?r.copy(n):this[t]=n}}toJSON(e){let t=e===void 0||typeof e==`string`;t&&(e={textures:{},images:{}});let n={metadata:{version:4.7,type:`Material`,generator:`Material.toJSON`}};n.uuid=this.uuid,n.type=this.type,n.blending=this.blending,n.side=this.side,n.shadowSide=this.shadowSide,n.vertexColors=this.vertexColors,n.opacity=this.opacity,n.transparent=this.transparent,n.blendSrc=this.blendSrc,n.blendDst=this.blendDst,n.blendEquation=this.blendEquation,n.blendSrcAlpha=this.blendSrcAlpha,n.blendDstAlpha=this.blendDstAlpha,n.blendEquationAlpha=this.blendEquationAlpha,n.blendColor=this.blendColor.getHex(),n.blendAlpha=this.blendAlpha,n.depthFunc=this.depthFunc,n.depthTest=this.depthTest,n.depthWrite=this.depthWrite,n.colorWrite=this.colorWrite,n.clipIntersection=this.clipIntersection,n.clipShadows=this.clipShadows,n.stencilWriteMask=this.stencilWriteMask,n.stencilFunc=this.stencilFunc,n.stencilRef=this.stencilRef,n.stencilFuncMask=this.stencilFuncMask,n.stencilFail=this.stencilFail,n.stencilZFail=this.stencilZFail,n.stencilZPass=this.stencilZPass,n.stencilWrite=this.stencilWrite,n.polygonOffset=this.polygonOffset,n.polygonOffsetFactor=this.polygonOffsetFactor,n.polygonOffsetUnits=this.polygonOffsetUnits,n.dithering=this.dithering,n.alphaTest=this.alphaTest,n.alphaHash=this.alphaHash,n.alphaToCoverage=this.alphaToCoverage,n.premultipliedAlpha=this.premultipliedAlpha,n.forceSinglePass=this.forceSinglePass,n.allowOverride=this.allowOverride,n.visible=this.visible,n.toneMapped=this.toneMapped,n.name=this.name,this.color&&this.color.isColor&&(n.color=this.color.getHex()),this.roughness!==void 0&&(n.roughness=this.roughness),this.metalness!==void 0&&(n.metalness=this.metalness),this.sheen!==void 0&&(n.sheen=this.sheen),this.sheenColor&&this.sheenColor.isColor&&(n.sheenColor=this.sheenColor.getHex()),this.sheenRoughness!==void 0&&(n.sheenRoughness=this.sheenRoughness),this.emissive&&this.emissive.isColor&&(n.emissive=this.emissive.getHex()),this.emissiveIntensity!==void 0&&(n.emissiveIntensity=this.emissiveIntensity),this.specular&&this.specular.isColor&&(n.specular=this.specular.getHex()),this.specularIntensity!==void 0&&(n.specularIntensity=this.specularIntensity),this.specularColor&&this.specularColor.isColor&&(n.specularColor=this.specularColor.getHex()),this.shininess!==void 0&&(n.shininess=this.shininess),this.clearcoat!==void 0&&(n.clearcoat=this.clearcoat),this.clearcoatRoughness!==void 0&&(n.clearcoatRoughness=this.clearcoatRoughness),this.diffuseRoughness!==void 0&&(n.diffuseRoughness=this.diffuseRoughness),this.diffuseRoughnessMap&&this.diffuseRoughnessMap.isTexture&&(n.diffuseRoughnessMap=this.diffuseRoughnessMap.toJSON(e).uuid),this.clearcoatMap&&this.clearcoatMap.isTexture&&(n.clearcoatMap=this.clearcoatMap.toJSON(e).uuid),this.clearcoatRoughnessMap&&this.clearcoatRoughnessMap.isTexture&&(n.clearcoatRoughnessMap=this.clearcoatRoughnessMap.toJSON(e).uuid),this.clearcoatNormalMap&&this.clearcoatNormalMap.isTexture&&(n.clearcoatNormalMap=this.clearcoatNormalMap.toJSON(e).uuid,n.clearcoatNormalScale=this.clearcoatNormalScale.toArray()),this.sheenColorMap&&this.sheenColorMap.isTexture&&(n.sheenColorMap=this.sheenColorMap.toJSON(e).uuid),this.sheenRoughnessMap&&this.sheenRoughnessMap.isTexture&&(n.sheenRoughnessMap=this.sheenRoughnessMap.toJSON(e).uuid),this.dispersion!==void 0&&(n.dispersion=this.dispersion),this.retroreflectivity!==void 0&&(n.retroreflectivity=this.retroreflectivity),this.iridescence!==void 0&&(n.iridescence=this.iridescence),this.iridescenceIOR!==void 0&&(n.iridescenceIOR=this.iridescenceIOR),this.iridescenceThicknessMinimum!==void 0&&(n.iridescenceThicknessMinimum=this.iridescenceThicknessMinimum),this.iridescenceThicknessMaximum!==void 0&&(n.iridescenceThicknessMaximum=this.iridescenceThicknessMaximum),this.iridescenceMap&&this.iridescenceMap.isTexture&&(n.iridescenceMap=this.iridescenceMap.toJSON(e).uuid),this.iridescenceThicknessMap&&this.iridescenceThicknessMap.isTexture&&(n.iridescenceThicknessMap=this.iridescenceThicknessMap.toJSON(e).uuid),this.anisotropy!==void 0&&(n.anisotropy=this.anisotropy),this.anisotropyRotation!==void 0&&(n.anisotropyRotation=this.anisotropyRotation),this.anisotropyMap&&this.anisotropyMap.isTexture&&(n.anisotropyMap=this.anisotropyMap.toJSON(e).uuid),this.map&&this.map.isTexture&&(n.map=this.map.toJSON(e).uuid),this.matcap&&this.matcap.isTexture&&(n.matcap=this.matcap.toJSON(e).uuid),this.alphaMap&&this.alphaMap.isTexture&&(n.alphaMap=this.alphaMap.toJSON(e).uuid),this.lightMap&&this.lightMap.isTexture&&(n.lightMap=this.lightMap.toJSON(e).uuid,n.lightMapIntensity=this.lightMapIntensity),this.aoMap&&this.aoMap.isTexture&&(n.aoMap=this.aoMap.toJSON(e).uuid,n.aoMapIntensity=this.aoMapIntensity),this.bumpMap&&this.bumpMap.isTexture&&(n.bumpMap=this.bumpMap.toJSON(e).uuid,n.bumpScale=this.bumpScale),this.normalMap&&this.normalMap.isTexture&&(n.normalMap=this.normalMap.toJSON(e).uuid,n.normalMapType=this.normalMapType,n.normalScale=this.normalScale.toArray()),this.displacementMap&&this.displacementMap.isTexture&&(n.displacementMap=this.displacementMap.toJSON(e).uuid,n.displacementScale=this.displacementScale,n.displacementBias=this.displacementBias),this.roughnessMap&&this.roughnessMap.isTexture&&(n.roughnessMap=this.roughnessMap.toJSON(e).uuid),this.metalnessMap&&this.metalnessMap.isTexture&&(n.metalnessMap=this.metalnessMap.toJSON(e).uuid),this.emissiveMap&&this.emissiveMap.isTexture&&(n.emissiveMap=this.emissiveMap.toJSON(e).uuid),this.specularMap&&this.specularMap.isTexture&&(n.specularMap=this.specularMap.toJSON(e).uuid),this.specularIntensityMap&&this.specularIntensityMap.isTexture&&(n.specularIntensityMap=this.specularIntensityMap.toJSON(e).uuid),this.specularColorMap&&this.specularColorMap.isTexture&&(n.specularColorMap=this.specularColorMap.toJSON(e).uuid),this.envMap&&this.envMap.isTexture&&(n.envMap=this.envMap.toJSON(e).uuid,this.combine!==void 0&&(n.combine=this.combine)),this.envMapRotation!==void 0&&(n.envMapRotation=this.envMapRotation.toArray()),this.envMapIntensity!==void 0&&(n.envMapIntensity=this.envMapIntensity),this.reflectivity!==void 0&&(n.reflectivity=this.reflectivity),this.refractionRatio!==void 0&&(n.refractionRatio=this.refractionRatio),this.gradientMap&&this.gradientMap.isTexture&&(n.gradientMap=this.gradientMap.toJSON(e).uuid),this.transmission!==void 0&&(n.transmission=this.transmission),this.transmissionMap&&this.transmissionMap.isTexture&&(n.transmissionMap=this.transmissionMap.toJSON(e).uuid),this.thickness!==void 0&&(n.thickness=this.thickness),this.thicknessMap&&this.thicknessMap.isTexture&&(n.thicknessMap=this.thicknessMap.toJSON(e).uuid),this.attenuationDistance!==void 0&&(n.attenuationDistance=this.attenuationDistance),this.attenuationColor!==void 0&&(n.attenuationColor=this.attenuationColor.getHex()),this.size!==void 0&&(n.size=this.size),this.sizeAttenuation!==void 0&&(n.sizeAttenuation=this.sizeAttenuation),Array.isArray(this.clippingPlanes)&&this.clippingPlanes.length>0&&(n.clippingPlanes=this.clippingPlanes.map(e=>e.toJSON())),this.rotation!==void 0&&(n.rotation=this.rotation),this.depthPacking!==void 0&&(n.depthPacking=this.depthPacking),this.linewidth!==void 0&&(n.linewidth=this.linewidth),this.linecap!==void 0&&(n.linecap=this.linecap),this.linejoin!==void 0&&(n.linejoin=this.linejoin),this.dashSize!==void 0&&(n.dashSize=this.dashSize),this.gapSize!==void 0&&(n.gapSize=this.gapSize),this.scale!==void 0&&(n.scale=this.scale),this.wireframe!==void 0&&(n.wireframe=this.wireframe),this.wireframeLinewidth!==void 0&&(n.wireframeLinewidth=this.wireframeLinewidth),this.wireframeLinecap!==void 0&&(n.wireframeLinecap=this.wireframeLinecap),this.wireframeLinejoin!==void 0&&(n.wireframeLinejoin=this.wireframeLinejoin),this.flatShading!==void 0&&(n.flatShading=this.flatShading),this.fog!==void 0&&(n.fog=this.fog),Object.keys(this.userData).length>0&&(n.userData=this.userData);function r(e){let t=[];for(let n in e){let r=e[n];delete r.metadata,t.push(r)}return t}if(t){let t=r(e.textures),i=r(e.images);t.length>0&&(n.textures=t),i.length>0&&(n.images=i)}return n}fromJSON(e,t){if(e.uuid!==void 0&&(this.uuid=e.uuid),e.name!==void 0&&(this.name=e.name),e.color!==void 0&&this.color!==void 0&&this.color.setHex(e.color),e.roughness!==void 0&&(this.roughness=e.roughness),e.metalness!==void 0&&(this.metalness=e.metalness),e.sheen!==void 0&&(this.sheen=e.sheen),e.sheenColor!==void 0&&(this.sheenColor=new W().setHex(e.sheenColor)),e.sheenRoughness!==void 0&&(this.sheenRoughness=e.sheenRoughness),e.emissive!==void 0&&this.emissive!==void 0&&this.emissive.setHex(e.emissive),e.specular!==void 0&&this.specular!==void 0&&this.specular.setHex(e.specular),e.specularIntensity!==void 0&&(this.specularIntensity=e.specularIntensity),e.specularColor!==void 0&&this.specularColor!==void 0&&this.specularColor.setHex(e.specularColor),e.shininess!==void 0&&(this.shininess=e.shininess),e.clearcoat!==void 0&&(this.clearcoat=e.clearcoat),e.clearcoatRoughness!==void 0&&(this.clearcoatRoughness=e.clearcoatRoughness),e.diffuseRoughness!==void 0&&(this.diffuseRoughness=e.diffuseRoughness),e.dispersion!==void 0&&(this.dispersion=e.dispersion),e.retroreflectivity!==void 0&&(this.retroreflectivity=e.retroreflectivity),e.iridescence!==void 0&&(this.iridescence=e.iridescence),e.iridescenceIOR!==void 0&&(this.iridescenceIOR=e.iridescenceIOR),e.iridescenceThicknessMinimum!==void 0&&(this.iridescenceThicknessMinimum=e.iridescenceThicknessMinimum),e.iridescenceThicknessMaximum!==void 0&&(this.iridescenceThicknessMaximum=e.iridescenceThicknessMaximum),e.iridescenceThicknessRange!==void 0&&(this.iridescenceThicknessMinimum=e.iridescenceThicknessRange[0],this.iridescenceThicknessMaximum=e.iridescenceThicknessRange[1]),e.transmission!==void 0&&(this.transmission=e.transmission),e.thickness!==void 0&&(this.thickness=e.thickness),e.attenuationDistance!==void 0&&(this.attenuationDistance=e.attenuationDistance),e.attenuationColor!==void 0&&this.attenuationColor!==void 0&&this.attenuationColor.setHex(e.attenuationColor),e.anisotropy!==void 0&&(this.anisotropy=e.anisotropy),e.anisotropyRotation!==void 0&&(this.anisotropyRotation=e.anisotropyRotation),e.fog!==void 0&&(this.fog=e.fog),e.flatShading!==void 0&&(this.flatShading=e.flatShading),e.blending!==void 0&&(this.blending=e.blending),e.combine!==void 0&&(this.combine=e.combine),e.side!==void 0&&(this.side=e.side),e.shadowSide!==void 0&&(this.shadowSide=e.shadowSide),e.opacity!==void 0&&(this.opacity=e.opacity),e.transparent!==void 0&&(this.transparent=e.transparent),e.alphaTest!==void 0&&(this.alphaTest=e.alphaTest),e.alphaHash!==void 0&&(this.alphaHash=e.alphaHash),e.depthFunc!==void 0&&(this.depthFunc=e.depthFunc),e.depthTest!==void 0&&(this.depthTest=e.depthTest),e.depthWrite!==void 0&&(this.depthWrite=e.depthWrite),e.colorWrite!==void 0&&(this.colorWrite=e.colorWrite),e.clippingPlanes!==void 0&&(this.clippingPlanes=e.clippingPlanes.map(e=>new Gr().fromJSON(e))),e.clipIntersection!==void 0&&(this.clipIntersection=e.clipIntersection),e.clipShadows!==void 0&&(this.clipShadows=e.clipShadows),e.depthPacking!==void 0&&(this.depthPacking=e.depthPacking),e.blendSrc!==void 0&&(this.blendSrc=e.blendSrc),e.blendDst!==void 0&&(this.blendDst=e.blendDst),e.blendEquation!==void 0&&(this.blendEquation=e.blendEquation),e.blendSrcAlpha!==void 0&&(this.blendSrcAlpha=e.blendSrcAlpha),e.blendDstAlpha!==void 0&&(this.blendDstAlpha=e.blendDstAlpha),e.blendEquationAlpha!==void 0&&(this.blendEquationAlpha=e.blendEquationAlpha),e.blendColor!==void 0&&this.blendColor!==void 0&&this.blendColor.setHex(e.blendColor),e.blendAlpha!==void 0&&(this.blendAlpha=e.blendAlpha),e.stencilWriteMask!==void 0&&(this.stencilWriteMask=e.stencilWriteMask),e.stencilFunc!==void 0&&(this.stencilFunc=e.stencilFunc),e.stencilRef!==void 0&&(this.stencilRef=e.stencilRef),e.stencilFuncMask!==void 0&&(this.stencilFuncMask=e.stencilFuncMask),e.stencilFail!==void 0&&(this.stencilFail=e.stencilFail),e.stencilZFail!==void 0&&(this.stencilZFail=e.stencilZFail),e.stencilZPass!==void 0&&(this.stencilZPass=e.stencilZPass),e.stencilWrite!==void 0&&(this.stencilWrite=e.stencilWrite),e.wireframe!==void 0&&(this.wireframe=e.wireframe),e.wireframeLinewidth!==void 0&&(this.wireframeLinewidth=e.wireframeLinewidth),e.wireframeLinecap!==void 0&&(this.wireframeLinecap=e.wireframeLinecap),e.wireframeLinejoin!==void 0&&(this.wireframeLinejoin=e.wireframeLinejoin),e.rotation!==void 0&&(this.rotation=e.rotation),e.linewidth!==void 0&&(this.linewidth=e.linewidth),e.linecap!==void 0&&(this.linecap=e.linecap),e.linejoin!==void 0&&(this.linejoin=e.linejoin),e.dashSize!==void 0&&(this.dashSize=e.dashSize),e.gapSize!==void 0&&(this.gapSize=e.gapSize),e.scale!==void 0&&(this.scale=e.scale),e.polygonOffset!==void 0&&(this.polygonOffset=e.polygonOffset),e.polygonOffsetFactor!==void 0&&(this.polygonOffsetFactor=e.polygonOffsetFactor),e.polygonOffsetUnits!==void 0&&(this.polygonOffsetUnits=e.polygonOffsetUnits),e.dithering!==void 0&&(this.dithering=e.dithering),e.alphaToCoverage!==void 0&&(this.alphaToCoverage=e.alphaToCoverage),e.premultipliedAlpha!==void 0&&(this.premultipliedAlpha=e.premultipliedAlpha),e.forceSinglePass!==void 0&&(this.forceSinglePass=e.forceSinglePass),e.allowOverride!==void 0&&(this.allowOverride=e.allowOverride),e.visible!==void 0&&(this.visible=e.visible),e.toneMapped!==void 0&&(this.toneMapped=e.toneMapped),e.userData!==void 0&&(this.userData=e.userData),e.vertexColors!==void 0&&(this.vertexColors=typeof e.vertexColors==`number`?e.vertexColors>0:e.vertexColors),e.size!==void 0&&(this.size=e.size),e.sizeAttenuation!==void 0&&(this.sizeAttenuation=e.sizeAttenuation),e.map!==void 0&&(this.map=t[e.map]||null),e.matcap!==void 0&&(this.matcap=t[e.matcap]||null),e.alphaMap!==void 0&&(this.alphaMap=t[e.alphaMap]||null),e.bumpMap!==void 0&&(this.bumpMap=t[e.bumpMap]||null),e.bumpScale!==void 0&&(this.bumpScale=e.bumpScale),e.normalMap!==void 0&&(this.normalMap=t[e.normalMap]||null),e.normalMapType!==void 0&&(this.normalMapType=e.normalMapType),e.normalScale!==void 0){let t=e.normalScale;Array.isArray(t)===!1&&(t=[t,t]),this.normalScale=new B().fromArray(t)}return e.displacementMap!==void 0&&(this.displacementMap=t[e.displacementMap]||null),e.displacementScale!==void 0&&(this.displacementScale=e.displacementScale),e.displacementBias!==void 0&&(this.displacementBias=e.displacementBias),e.roughnessMap!==void 0&&(this.roughnessMap=t[e.roughnessMap]||null),e.metalnessMap!==void 0&&(this.metalnessMap=t[e.metalnessMap]||null),e.emissiveMap!==void 0&&(this.emissiveMap=t[e.emissiveMap]||null),e.emissiveIntensity!==void 0&&(this.emissiveIntensity=e.emissiveIntensity),e.specularMap!==void 0&&(this.specularMap=t[e.specularMap]||null),e.specularIntensityMap!==void 0&&(this.specularIntensityMap=t[e.specularIntensityMap]||null),e.specularColorMap!==void 0&&(this.specularColorMap=t[e.specularColorMap]||null),e.envMap!==void 0&&(this.envMap=t[e.envMap]||null),e.envMapRotation!==void 0&&this.envMapRotation.fromArray(e.envMapRotation),e.envMapIntensity!==void 0&&(this.envMapIntensity=e.envMapIntensity),e.reflectivity!==void 0&&(this.reflectivity=e.reflectivity),e.refractionRatio!==void 0&&(this.refractionRatio=e.refractionRatio),e.lightMap!==void 0&&(this.lightMap=t[e.lightMap]||null),e.lightMapIntensity!==void 0&&(this.lightMapIntensity=e.lightMapIntensity),e.aoMap!==void 0&&(this.aoMap=t[e.aoMap]||null),e.aoMapIntensity!==void 0&&(this.aoMapIntensity=e.aoMapIntensity),e.gradientMap!==void 0&&(this.gradientMap=t[e.gradientMap]||null),e.clearcoatMap!==void 0&&(this.clearcoatMap=t[e.clearcoatMap]||null),e.clearcoatRoughnessMap!==void 0&&(this.clearcoatRoughnessMap=t[e.clearcoatRoughnessMap]||null),e.clearcoatNormalMap!==void 0&&(this.clearcoatNormalMap=t[e.clearcoatNormalMap]||null),e.clearcoatNormalScale!==void 0&&(this.clearcoatNormalScale=new B().fromArray(e.clearcoatNormalScale)),e.diffuseRoughnessMap!==void 0&&(this.diffuseRoughnessMap=t[e.diffuseRoughnessMap]||null),e.iridescenceMap!==void 0&&(this.iridescenceMap=t[e.iridescenceMap]||null),e.iridescenceThicknessMap!==void 0&&(this.iridescenceThicknessMap=t[e.iridescenceThicknessMap]||null),e.transmissionMap!==void 0&&(this.transmissionMap=t[e.transmissionMap]||null),e.thicknessMap!==void 0&&(this.thicknessMap=t[e.thicknessMap]||null),e.anisotropyMap!==void 0&&(this.anisotropyMap=t[e.anisotropyMap]||null),e.sheenColorMap!==void 0&&(this.sheenColorMap=t[e.sheenColorMap]||null),e.sheenRoughnessMap!==void 0&&(this.sheenRoughnessMap=t[e.sheenRoughnessMap]||null),this}clone(){return new this.constructor().copy(this)}copy(e){this.name=e.name,this.blending=e.blending,this.side=e.side,this.vertexColors=e.vertexColors,this.opacity=e.opacity,this.transparent=e.transparent,this.blendSrc=e.blendSrc,this.blendDst=e.blendDst,this.blendEquation=e.blendEquation,this.blendSrcAlpha=e.blendSrcAlpha,this.blendDstAlpha=e.blendDstAlpha,this.blendEquationAlpha=e.blendEquationAlpha,this.blendColor.copy(e.blendColor),this.blendAlpha=e.blendAlpha,this.depthFunc=e.depthFunc,this.depthTest=e.depthTest,this.depthWrite=e.depthWrite,this.stencilWriteMask=e.stencilWriteMask,this.stencilFunc=e.stencilFunc,this.stencilRef=e.stencilRef,this.stencilFuncMask=e.stencilFuncMask,this.stencilFail=e.stencilFail,this.stencilZFail=e.stencilZFail,this.stencilZPass=e.stencilZPass,this.stencilWrite=e.stencilWrite;let t=e.clippingPlanes,n=null;if(t!==null){let e=t.length;n=Array(e);for(let r=0;r!==e;++r)n[r]=t[r].clone()}return this.clippingPlanes=n,this.clipIntersection=e.clipIntersection,this.clipShadows=e.clipShadows,this.shadowSide=e.shadowSide,this.colorWrite=e.colorWrite,this.precision=e.precision,this.polygonOffset=e.polygonOffset,this.polygonOffsetFactor=e.polygonOffsetFactor,this.polygonOffsetUnits=e.polygonOffsetUnits,this.dithering=e.dithering,this.alphaTest=e.alphaTest,this.alphaHash=e.alphaHash,this.alphaToCoverage=e.alphaToCoverage,this.premultipliedAlpha=e.premultipliedAlpha,this.forceSinglePass=e.forceSinglePass,this.allowOverride=e.allowOverride,this.visible=e.visible,this.toneMapped=e.toneMapped,this.userData=JSON.parse(JSON.stringify(e.userData)),this}dispose(){this.dispatchEvent({type:`dispose`})}set needsUpdate(e){e===!0&&this.version++}},Jr=new V,Yr=new V,Xr=new V,Zr=new V,Qr=class{constructor(e=new V,t=new V(0,0,-1)){this.origin=e,this.direction=t}set(e,t){return this.origin.copy(e),this.direction.copy(t),this}copy(e){return this.origin.copy(e.origin),this.direction.copy(e.direction),this}at(e,t){return t.copy(this.origin).addScaledVector(this.direction,e)}lookAt(e){return this.direction.copy(e).sub(this.origin).normalize(),this}recast(e){return this.origin.copy(this.at(e,Jr)),this}closestPointToPoint(e,t){t.subVectors(e,this.origin);let n=t.dot(this.direction);return n<0?t.copy(this.origin):t.copy(this.origin).addScaledVector(this.direction,n)}distanceToPoint(e){return Math.sqrt(this.distanceSqToPoint(e))}distanceSqToPoint(e){let t=Jr.subVectors(e,this.origin).dot(this.direction);return t<0?this.origin.distanceToSquared(e):(Jr.copy(this.origin).addScaledVector(this.direction,t),Jr.distanceToSquared(e))}distanceSqToSegment(e,t,n,r){Yr.copy(e).add(t).multiplyScalar(.5),Xr.copy(t).sub(e).normalize(),Zr.copy(this.origin).sub(Yr);let i=e.distanceTo(t)*.5,a=-this.direction.dot(Xr),o=Zr.dot(this.direction),s=-Zr.dot(Xr),c=Zr.lengthSq(),l=Math.abs(1-a*a),u,d,f,p;if(l>0){if(u=a*s-o,d=a*o-s,p=i*l,u>=0){if(d>=-p){if(d<=p){let e=1/l;u*=e,d*=e,f=u*(u+a*d+2*o)+d*(a*u+d+2*s)+c}else d=i,u=Math.max(0,-(a*d+o)),f=-u*u+d*(d+2*s)+c}else d=-i,u=Math.max(0,-(a*d+o)),f=-u*u+d*(d+2*s)+c}else d<=-p?(u=Math.max(0,-(-a*i+o)),d=u>0?-i:Math.min(Math.max(-i,-s),i),f=-u*u+d*(d+2*s)+c):d<=p?(u=0,d=Math.min(Math.max(-i,-s),i),f=d*(d+2*s)+c):(u=Math.max(0,-(a*i+o)),d=u>0?i:Math.min(Math.max(-i,-s),i),f=-u*u+d*(d+2*s)+c)}else d=a>0?-i:i,u=Math.max(0,-(a*d+o)),f=-u*u+d*(d+2*s)+c;return n&&n.copy(this.origin).addScaledVector(this.direction,u),r&&r.copy(Yr).addScaledVector(Xr,d),f}intersectSphere(e,t){if(e.radius<0)return null;Jr.subVectors(e.center,this.origin);let n=Jr.dot(this.direction),r=Jr.dot(Jr)-n*n,i=e.radius*e.radius;if(r>i)return null;let a=Math.sqrt(i-r),o=n-a,s=n+a;return s<0?null:o<0?this.at(s,t):this.at(o,t)}intersectsSphere(e){return e.radius<0?!1:this.distanceSqToPoint(e.center)<=e.radius*e.radius}distanceToPlane(e){let t=e.normal.dot(this.direction);if(t===0)return e.distanceToPoint(this.origin)===0?0:null;let n=-(this.origin.dot(e.normal)+e.constant)/t;return n>=0?n:null}intersectPlane(e,t){let n=this.distanceToPlane(e);return n===null?null:this.at(n,t)}intersectsPlane(e){let t=e.distanceToPoint(this.origin);return t===0||e.normal.dot(this.direction)*t<0}intersectBox(e,t){let n,r,i,a,o,s,c=1/this.direction.x,l=1/this.direction.y,u=1/this.direction.z,d=this.origin;return c>=0?(n=(e.min.x-d.x)*c,r=(e.max.x-d.x)*c):(n=(e.max.x-d.x)*c,r=(e.min.x-d.x)*c),l>=0?(i=(e.min.y-d.y)*l,a=(e.max.y-d.y)*l):(i=(e.max.y-d.y)*l,a=(e.min.y-d.y)*l),n>a||i>r||((i>n||isNaN(n))&&(n=i),(a<r||isNaN(r))&&(r=a),u>=0?(o=(e.min.z-d.z)*u,s=(e.max.z-d.z)*u):(o=(e.max.z-d.z)*u,s=(e.min.z-d.z)*u),n>s||o>r)||((o>n||n!==n)&&(n=o),(s<r||r!==r)&&(r=s),r<0)?null:this.at(n>=0?n:r,t)}intersectsBox(e){return this.intersectBox(e,Jr)!==null}intersectTriangle(e,t,n,r,i){let a=this.origin,o=this.direction,s=o.x,c=o.y,l=o.z,u=e.x-a.x,d=e.y-a.y,f=e.z-a.z,p=t.x-a.x,m=t.y-a.y,h=t.z-a.z,g=n.x-a.x,_=n.y-a.y,v=n.z-a.z,y=Math.abs(s),b=Math.abs(c),x=Math.abs(l),S,C,w,T,E,D,O,k,A,ee,te,ne;if(y>=b&&y>=x?(w=s,D=u,A=p,ne=g,s>=0?(S=c,C=l,T=d,E=f,O=m,k=h,ee=_,te=v):(S=l,C=c,T=f,E=d,O=h,k=m,ee=v,te=_)):b>=x?(w=c,D=d,A=m,ne=_,c>=0?(S=l,C=s,T=f,E=u,O=h,k=p,ee=v,te=g):(S=s,C=l,T=u,E=f,O=p,k=h,ee=g,te=v)):(w=l,D=f,A=h,ne=v,l>=0?(S=s,C=c,T=u,E=d,O=p,k=m,ee=g,te=_):(S=c,C=s,T=d,E=u,O=m,k=p,ee=_,te=g)),w===0)return null;let j=S/w,re=C/w,M=1/w,ie=T-j*D,ae=E-re*D,oe=O-j*A,se=k-re*A,ce=ee-j*ne,le=te-re*ne,ue=ce*se-le*oe,N=ie*le-ae*ce,de=oe*ae-se*ie;if(r){if(ue<0||N<0||de<0)return null}else if((ue<0||N<0||de<0)&&(ue>0||N>0||de>0))return null;let fe=ue+N+de;if(fe===0)return null;let pe=M*(ue*D+N*A+de*ne);return(fe>0?pe<0:pe>0)?null:this.at(pe/fe,i)}applyMatrix4(e){return this.origin.applyMatrix4(e),this.direction.transformDirection(e),this}equals(e){return e.origin.equals(this.origin)&&e.direction.equals(this.direction)}clone(){return new this.constructor().copy(this)}},$r=class extends qr{constructor(e){super(),this.isMeshBasicMaterial=!0,this.type=`MeshBasicMaterial`,this.color=new W(16777215),this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.specularMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new mn,this.combine=0,this.reflectivity=1,this.refractionRatio=.98,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap=`round`,this.wireframeLinejoin=`round`,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.lightMap=e.lightMap,this.lightMapIntensity=e.lightMapIntensity,this.aoMap=e.aoMap,this.aoMapIntensity=e.aoMapIntensity,this.specularMap=e.specularMap,this.alphaMap=e.alphaMap,this.envMap=e.envMap,this.envMapRotation.copy(e.envMapRotation),this.combine=e.combine,this.reflectivity=e.reflectivity,this.refractionRatio=e.refractionRatio,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.wireframeLinecap=e.wireframeLinecap,this.wireframeLinejoin=e.wireframeLinejoin,this.fog=e.fog,this}},ei=new H,ti=new Qr,ni=new kr,ri=new V,ii=new V,ai=new V,oi=new V,si=new V,ci=new V,li=new V,ui=new V,q=class extends jn{constructor(e=new Lr,t=new $r){super(),this.isMesh=!0,this.type=`Mesh`,this.geometry=e,this.material=t,this.morphTargetDictionary=void 0,this.morphTargetInfluences=void 0,this.count=1,this.updateMorphTargets()}copy(e,t){return super.copy(e,t),this.morphTargetInfluences=e.morphTargetInfluences===void 0?void 0:e.morphTargetInfluences.slice(),this.morphTargetDictionary=e.morphTargetDictionary===void 0?void 0:Object.assign({},e.morphTargetDictionary),this.material=Array.isArray(e.material)?e.material.slice():e.material,this.geometry=e.geometry,this}updateMorphTargets(){let e=this.geometry.morphAttributes,t=Object.keys(e);if(t.length>0){let n=e[t[0]];if(n!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let e=0,t=n.length;e<t;e++){let t=n[e].name||String(e);this.morphTargetInfluences.push(0),this.morphTargetDictionary[t]=e}}}}getVertexPosition(e,t){let n=this.geometry,r=n.attributes.position,i=n.morphAttributes.position,a=n.morphTargetsRelative;t.fromBufferAttribute(r,e);let o=this.morphTargetInfluences;if(i&&o){ci.set(0,0,0);for(let n=0,r=i.length;n<r;n++){let r=o[n],s=i[n];r!==0&&(si.fromBufferAttribute(s,e),a?ci.addScaledVector(si,r):ci.addScaledVector(si.sub(t),r))}t.add(ci)}return t}intersectsFrustum(e){return e.intersectsObject(this)}raycast(e,t){let n=this.geometry,r=this.material,i=this.matrixWorld;r!==void 0&&(n.boundingSphere===null&&n.computeBoundingSphere(),ni.copy(n.boundingSphere),ni.applyMatrix4(i),ti.copy(e.ray).recast(e.near),!(ni.containsPoint(ti.origin)===!1&&(ti.intersectSphere(ni,ri)===null||ti.origin.distanceToSquared(ri)>(e.far-e.near)**2))&&(ei.copy(i).invert(),ti.copy(e.ray).applyMatrix4(ei),(n.boundingBox===null||ti.intersectsBox(n.boundingBox)!==!1)&&this._computeIntersections(e,t,ti)))}_computeIntersections(e,t,n){let r,i=this.geometry,a=this.material,o=i.index,s=i.attributes.position,c=i.attributes.uv,l=i.attributes.uv1,u=i.attributes.normal,d=i.groups,f=i.drawRange;if(o!==null){if(Array.isArray(a))for(let i=0,s=d.length;i<s;i++){let s=d[i],p=a[s.materialIndex],m=Math.max(s.start,f.start),h=Math.min(o.count,Math.min(s.start+s.count,f.start+f.count));for(let i=m,a=h;i<a;i+=3){let a=o.getX(i),d=o.getX(i+1),f=o.getX(i+2);r=fi(this,p,e,n,c,l,u,a,d,f),r&&(r.faceIndex=Math.floor(i/3),r.face.materialIndex=s.materialIndex,t.push(r))}}else{let i=Math.max(0,f.start),s=Math.min(o.count,f.start+f.count);for(let d=i,f=s;d<f;d+=3){let i=o.getX(d),s=o.getX(d+1),f=o.getX(d+2);r=fi(this,a,e,n,c,l,u,i,s,f),r&&(r.faceIndex=Math.floor(d/3),t.push(r))}}}else if(s!==void 0){if(Array.isArray(a))for(let i=0,o=d.length;i<o;i++){let o=d[i],p=a[o.materialIndex],m=Math.max(o.start,f.start),h=Math.min(s.count,Math.min(o.start+o.count,f.start+f.count));for(let i=m,a=h;i<a;i+=3){let a=i,s=i+1,d=i+2;r=fi(this,p,e,n,c,l,u,a,s,d),r&&(r.faceIndex=Math.floor(i/3),r.face.materialIndex=o.materialIndex,t.push(r))}}else{let i=Math.max(0,f.start),o=Math.min(s.count,f.start+f.count);for(let s=i,d=o;s<d;s+=3){let i=s,o=s+1,d=s+2;r=fi(this,a,e,n,c,l,u,i,o,d),r&&(r.faceIndex=Math.floor(s/3),t.push(r))}}}}};function di(e,t,n,r,i,a,o,s){let c;if(c=t.side===1?r.intersectTriangle(o,a,i,!0,s):r.intersectTriangle(i,a,o,t.side===0,s),c===null)return null;ui.copy(s),ui.applyMatrix4(e.matrixWorld);let l=n.ray.origin.distanceTo(ui);return l<n.near||l>n.far?null:{distance:l,point:ui.clone(),object:e}}function fi(e,t,n,r,i,a,o,s,c,l){e.getVertexPosition(s,ii),e.getVertexPosition(c,ai),e.getVertexPosition(l,oi);let u=di(e,t,n,r,ii,ai,oi,li);if(u){let e=new V;er.getBarycoord(li,ii,ai,oi,e),i&&(u.uv=er.getInterpolatedAttribute(i,s,c,l,e,new B)),a&&(u.uv1=er.getInterpolatedAttribute(a,s,c,l,e,new B)),o&&(u.normal=er.getInterpolatedAttribute(o,s,c,l,e,new V),u.normal.dot(r.direction)>0&&u.normal.multiplyScalar(-1));let t={a:s,b:c,c:l,normal:new V,materialIndex:0};er.getNormal(ii,ai,oi,t.normal),u.face=t,u.barycoord=e}return u}var pi=new $t,mi=new $t,hi=new $t,gi=new $t,_i=new H,vi=new V,yi=new kr,bi=new H,xi=new Qr,Si=class extends q{constructor(t,n){super(t,n),this.isSkinnedMesh=!0,this.type=`SkinnedMesh`,this.bindMode=e,this.bindMatrix=new H,this.bindMatrixInverse=new H,this.boundingBox=null,this.boundingSphere=null}computeBoundingBox(){let e=this.geometry;this.boundingBox===null&&(this.boundingBox=new tr),this.boundingBox.makeEmpty();let t=e.getAttribute(`position`);for(let e=0;e<t.count;e++)this.getVertexPosition(e,vi),this.boundingBox.expandByPoint(vi)}computeBoundingSphere(){let e=this.geometry;this.boundingSphere===null&&(this.boundingSphere=new kr),this.boundingSphere.makeEmpty();let t=e.getAttribute(`position`);for(let e=0;e<t.count;e++)this.getVertexPosition(e,vi),this.boundingSphere.expandByPoint(vi)}copy(e,t){return super.copy(e,t),this.bindMode=e.bindMode,this.bindMatrix.copy(e.bindMatrix),this.bindMatrixInverse.copy(e.bindMatrixInverse),this.skeleton=e.skeleton,this.boundingBox=e.boundingBox===null?null:e.boundingBox.clone(),this.boundingSphere=e.boundingSphere===null?null:e.boundingSphere.clone(),this}raycast(e,t){let n=this.material,r=this.matrixWorld;n!==void 0&&(this.boundingSphere===null&&this.computeBoundingSphere(),yi.copy(this.boundingSphere),yi.applyMatrix4(r),e.ray.intersectsSphere(yi)!==!1&&(bi.copy(r).invert(),xi.copy(e.ray).applyMatrix4(bi),(this.boundingBox===null||xi.intersectsBox(this.boundingBox)!==!1)&&this._computeIntersections(e,t,xi)))}getVertexPosition(e,t){return super.getVertexPosition(e,t),this.applyBoneTransform(e,t),t}bind(e,t){this.skeleton=e,t===void 0&&(this.updateMatrixWorld(!0),this.skeleton.calculateInverses(),t=this.matrixWorld),this.bindMatrix.copy(t),this.bindMatrixInverse.copy(t).invert()}pose(){this.skeleton.pose()}normalizeSkinWeights(){let e=new $t,t=this.geometry.attributes.skinWeight;for(let n=0,r=t.count;n<r;n++){e.fromBufferAttribute(t,n);let r=1/e.manhattanLength();r===1/0?e.set(1,0,0,0):e.multiplyScalar(r),t.setXYZW(n,e.x,e.y,e.z,e.w)}}updateMatrixWorld(e){super.updateMatrixWorld(e),this.bindMode===`attached`?this.bindMatrixInverse.copy(this.matrixWorld).invert():this.bindMode===`detached`?this.bindMatrixInverse.copy(this.bindMatrix).invert():L(`SkinnedMesh: Unrecognized bindMode: `+this.bindMode)}applyBoneTransform(e,t){let n=this.skeleton,r=this.geometry;mi.fromBufferAttribute(r.attributes.skinIndex,e),hi.fromBufferAttribute(r.attributes.skinWeight,e),t.isVector4?(pi.copy(t),t.set(0,0,0,0)):(pi.set(t.x,t.y,t.z,1),t.set(0,0,0)),pi.applyMatrix4(this.bindMatrix);for(let e=0;e<4;e++){let r=hi.getComponent(e);if(r!==0){let i=mi.getComponent(e);_i.multiplyMatrices(n.bones[i].matrixWorld,n.boneInverses[i]),t.addScaledVector(gi.copy(pi).applyMatrix4(_i),r)}}return t.isVector4&&(t.w=pi.w),t.applyMatrix4(this.bindMatrixInverse)}},Ci=class extends jn{constructor(){super(),this.isBone=!0,this.type=`Bone`}},wi=class extends Qt{constructor(e=null,t=1,n=1,r,a,o,s,c,l=i,u=i,d,f){super(null,o,s,c,l,u,r,a,d,f),this.isDataTexture=!0,this.image={data:e,width:t,height:n},this.generateMipmaps=!1,this.flipY=!1,this.unpackAlignment=1}},Ti=new H,Ei=new H,Di=class e{constructor(e=[],t=[]){this.uuid=dt(),this.bones=e.slice(0),this.boneInverses=t,this.boneMatrices=null,this.previousBoneMatrices=null,this.boneTexture=null,this.previousBoneTexture=null,this.init()}init(){let e=this.bones,t=this.boneInverses;if(this.boneMatrices=new Float32Array(e.length*16),t.length===0)this.calculateInverses();else if(e.length!==t.length){L(`Skeleton: Number of inverse bone matrices does not match amount of bones.`),this.boneInverses=[];for(let e=0,t=this.bones.length;e<t;e++)this.boneInverses.push(new H)}}calculateInverses(){this.boneInverses.length=0;for(let e=0,t=this.bones.length;e<t;e++){let t=new H;this.bones[e]&&t.copy(this.bones[e].matrixWorld).invert(),this.boneInverses.push(t)}}pose(){for(let e=0,t=this.bones.length;e<t;e++){let t=this.bones[e];t&&t.matrixWorld.copy(this.boneInverses[e]).invert()}for(let e=0,t=this.bones.length;e<t;e++){let t=this.bones[e];t&&(t.parent&&t.parent.isBone?(t.matrix.copy(t.parent.matrixWorld).invert(),t.matrix.multiply(t.matrixWorld)):t.matrix.copy(t.matrixWorld),t.matrix.decompose(t.position,t.quaternion,t.scale))}}update(){let e=this.bones,t=this.boneInverses,n=this.boneMatrices,r=this.boneTexture;for(let r=0,i=e.length;r<i;r++){let i=e[r]?e[r].matrixWorld:Ei;Ti.multiplyMatrices(i,t[r]),Ti.toArray(n,r*16)}r!==null&&(r.needsUpdate=!0)}clone(){return new e(this.bones,this.boneInverses)}computeBoneTexture(){let e=Math.sqrt(this.bones.length*4);e=Math.ceil(e/4)*4,e=Math.max(e,4);let t=new Float32Array(e*e*4);t.set(this.boneMatrices);let n=new wi(t,e,e,T,g);return n.needsUpdate=!0,this.boneMatrices=t,this.boneTexture=n,this}getBoneByName(e){for(let t=0,n=this.bones.length;t<n;t++){let n=this.bones[t];if(n.name===e)return n}}dispose(){this.boneTexture!==null&&(this.boneTexture.dispose(),this.boneTexture=null),this.previousBoneTexture!==null&&(this.previousBoneTexture.dispose(),this.previousBoneTexture=null)}fromJSON(e,t){this.uuid=e.uuid;for(let n=0,r=e.bones.length;n<r;n++){let r=e.bones[n],i=t[r];i===void 0&&(L(`Skeleton: No bone found with UUID:`,r),i=new Ci),this.bones.push(i),this.boneInverses.push(new H().fromArray(e.boneInverses[n]))}return this.init(),this}toJSON(){let e={metadata:{version:4.7,type:`Skeleton`,generator:`Skeleton.toJSON`},bones:[],boneInverses:[]};e.uuid=this.uuid;let t=this.bones,n=this.boneInverses;for(let r=0,i=t.length;r<i;r++){let i=t[r];e.bones.push(i.uuid);let a=n[r];e.boneInverses.push(a.toArray())}return e}},Oi=class extends G{constructor(e,t,n,r=1){super(e,t,n),this.isInstancedBufferAttribute=!0,this.meshPerAttribute=r}copy(e){return super.copy(e),this.meshPerAttribute=e.meshPerAttribute,this}toJSON(){let e=super.toJSON();return e.meshPerAttribute=this.meshPerAttribute,e.isInstancedBufferAttribute=!0,e}},ki=new H,Ai=new H,ji=[],Mi=new tr,Ni=new H,Pi=new q,Fi=new kr,Ii=class extends q{constructor(e,t,n){super(e,t),this.isInstancedMesh=!0,this.instanceMatrix=new Oi(new Float32Array(n*16),16),this.instanceColor=null,this.morphTexture=null,this.count=n,this.boundingBox=null,this.boundingSphere=null;for(let e=0;e<n;e++)this.setMatrixAt(e,Ni)}computeBoundingBox(){let e=this.geometry,t=this.count;this.boundingBox===null&&(this.boundingBox=new tr),e.boundingBox===null&&e.computeBoundingBox(),this.boundingBox.makeEmpty();for(let n=0;n<t;n++)this.getMatrixAt(n,ki),Mi.copy(e.boundingBox).applyMatrix4(ki),this.boundingBox.union(Mi)}computeBoundingSphere(){let e=this.geometry,t=this.count;this.boundingSphere===null&&(this.boundingSphere=new kr),e.boundingSphere===null&&e.computeBoundingSphere(),this.boundingSphere.makeEmpty();for(let n=0;n<t;n++)this.getMatrixAt(n,ki),Fi.copy(e.boundingSphere).applyMatrix4(ki),this.boundingSphere.union(Fi)}copy(e,t){return super.copy(e,t),this.instanceMatrix.copy(e.instanceMatrix),this.morphTexture=e.morphTexture===null?null:e.morphTexture.clone(),this.instanceColor=e.instanceColor===null?null:e.instanceColor.clone(),this.count=e.count,this.boundingBox=e.boundingBox===null?null:e.boundingBox.clone(),this.boundingSphere=e.boundingSphere===null?null:e.boundingSphere.clone(),this}getColorAt(e,t){return this.instanceColor===null?t.setRGB(1,1,1):t.fromArray(this.instanceColor.array,e*3)}getMatrixAt(e,t){return t.fromArray(this.instanceMatrix.array,e*16)}getMorphAt(e,t){let n=t.morphTargetInfluences,r=this.morphTexture.source.data.data,i=e*(n.length+1)+1;for(let e=0;e<n.length;e++)n[e]=r[i+e]}raycast(e,t){let n=this.matrixWorld,r=this.count;if(Pi.geometry=this.geometry,Pi.material=this.material,Pi.material!==void 0&&(this.boundingSphere===null&&this.computeBoundingSphere(),Fi.copy(this.boundingSphere),Fi.applyMatrix4(n),e.ray.intersectsSphere(Fi)!==!1))for(let i=0;i<r;i++){this.getMatrixAt(i,ki),Ai.multiplyMatrices(n,ki),Pi.matrixWorld=Ai,Pi.raycast(e,ji);for(let e=0,n=ji.length;e<n;e++){let n=ji[e];n.instanceId=i,n.object=this,t.push(n)}ji.length=0}}setColorAt(e,t){return this.instanceColor===null&&(this.instanceColor=new Oi(new Float32Array(this.instanceMatrix.count*3).fill(1),3)),t.toArray(this.instanceColor.array,e*3),this}setMatrixAt(e,t){return t.toArray(this.instanceMatrix.array,e*16),this}setMorphAt(e,t){let n=t.morphTargetInfluences,r=n.length+1;this.morphTexture===null&&(this.morphTexture=new wi(new Float32Array(r*this.count),r,this.count,O,g));let i=this.morphTexture.source.data.data,a=0;for(let e=0;e<n.length;e++)a+=n[e];let o=this.geometry.morphTargetsRelative?1:1-a,s=r*e;return i[s]=o,i.set(n,s+1),this}updateMorphTargets(){}dispose(){super.dispose(),this.instanceMatrix.dispose(),this.instanceColor!==null&&this.instanceColor.dispose(),this.morphTexture!==null&&(this.morphTexture.dispose(),this.morphTexture=null)}},Li=new kr,Ri=new B(.5,.5),zi=new V,Bi=class{constructor(e=new Gr,t=new Gr,n=new Gr,r=new Gr,i=new Gr,a=new Gr){this.planes=[e,t,n,r,i,a]}set(e,t,n,r,i,a){let o=this.planes;return o[0].copy(e),o[1].copy(t),o[2].copy(n),o[3].copy(r),o[4].copy(i),o[5].copy(a),this}copy(e){let t=this.planes;for(let n=0;n<6;n++)t[n].copy(e.planes[n]);return this}setFromProjectionMatrix(e,t=Ye,n=!1){let r=this.planes,i=e.elements,a=i[0],o=i[1],s=i[2],c=i[3],l=i[4],u=i[5],d=i[6],f=i[7],p=i[8],m=i[9],h=i[10],g=i[11],_=i[12],v=i[13],y=i[14],b=i[15];if(r[0].setComponents(c-a,f-l,g-p,b-_).normalize(),r[1].setComponents(c+a,f+l,g+p,b+_).normalize(),r[2].setComponents(c+o,f+u,g+m,b+v).normalize(),r[3].setComponents(c-o,f-u,g-m,b-v).normalize(),n)r[4].setComponents(s,d,h,y).normalize(),r[5].setComponents(c-s,f-d,g-h,b-y).normalize();else if(r[4].setComponents(c-s,f-d,g-h,b-y).normalize(),t===2e3)r[5].setComponents(c+s,f+d,g+h,b+y).normalize();else if(t===2001)r[5].setComponents(s,d,h,y).normalize();else throw Error(`THREE.Frustum.setFromProjectionMatrix(): Invalid coordinate system: `+t);return this}intersectsObject(e){if(e.boundingSphere!==void 0)e.boundingSphere===null&&e.computeBoundingSphere(),Li.copy(e.boundingSphere).applyMatrix4(e.matrixWorld);else{let t=e.geometry;t.boundingSphere===null&&t.computeBoundingSphere(),Li.copy(t.boundingSphere).applyMatrix4(e.matrixWorld)}return this.intersectsSphere(Li)}intersectsSprite(e){return Li.center.set(0,0,0),Li.radius=.7071067811865476+Ri.distanceTo(e.center),Li.applyMatrix4(e.matrixWorld),this.intersectsSphere(Li)}intersectsSphere(e){let t=this.planes,n=e.center,r=-e.radius;for(let e=0;e<6;e++)if(t[e].distanceToPoint(n)<r)return!1;return!0}intersectsBox(e){let t=this.planes;for(let n=0;n<6;n++){let r=t[n];if(zi.x=r.normal.x>0?e.max.x:e.min.x,zi.y=r.normal.y>0?e.max.y:e.min.y,zi.z=r.normal.z>0?e.max.z:e.min.z,r.distanceToPoint(zi)<0)return!1}return!0}containsPoint(e){let t=this.planes;for(let n=0;n<6;n++)if(t[n].distanceToPoint(e)<0)return!1;return!0}clone(){return new this.constructor().copy(this)}},Vi=new H,Hi=class e{constructor(){this.coordinateSystem=Ye,this._frustums=[],this._count=0}setFromArrayCamera(e){let t=e.cameras,n=this._frustums;for(let e=0;e<t.length;e++){let r=t[e];Vi.multiplyMatrices(r.projectionMatrix,r.matrixWorldInverse),n[e]===void 0&&(n[e]=new Bi),n[e].setFromProjectionMatrix(Vi,r.coordinateSystem,r.reversedDepth)}return this._count=t.length,this}getFrustum(e){return this._frustums[e]}intersectsObject(e){let t=this._frustums;for(let n=0;n<this._count;n++)if(t[n].intersectsObject(e))return!0;return!1}intersectsSprite(e){let t=this._frustums;for(let n=0;n<this._count;n++)if(t[n].intersectsSprite(e))return!0;return!1}intersectsSphere(e){let t=this._frustums;for(let n=0;n<this._count;n++)if(t[n].intersectsSphere(e))return!0;return!1}intersectsBox(e){let t=this._frustums;for(let n=0;n<this._count;n++)if(t[n].intersectsBox(e))return!0;return!1}containsPoint(e){let t=this._frustums;for(let n=0;n<this._count;n++)if(t[n].containsPoint(e))return!0;return!1}copy(e){this.coordinateSystem=e.coordinateSystem;let t=this._frustums,n=e._frustums;for(let r=0;r<e._count;r++)t[r]===void 0&&(t[r]=new Bi),t[r].copy(n[r]);return this._count=e._count,this}clone(){return new e().copy(this)}},Ui=class extends qr{constructor(e){super(),this.isLineBasicMaterial=!0,this.type=`LineBasicMaterial`,this.color=new W(16777215),this.map=null,this.linewidth=1,this.linecap=`round`,this.linejoin=`round`,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.linewidth=e.linewidth,this.linecap=e.linecap,this.linejoin=e.linejoin,this.fog=e.fog,this}},Wi=new V,Gi=new V,Ki=new H,qi=new Qr,Ji=new kr,Yi=new V,Xi=new V,Zi=class extends jn{constructor(e=new Lr,t=new Ui){super(),this.isLine=!0,this.type=`Line`,this.geometry=e,this.material=t,this.morphTargetDictionary=void 0,this.morphTargetInfluences=void 0,this.updateMorphTargets()}copy(e,t){return super.copy(e,t),this.morphTargetInfluences=e.morphTargetInfluences===void 0?void 0:e.morphTargetInfluences.slice(),this.morphTargetDictionary=e.morphTargetDictionary===void 0?void 0:Object.assign({},e.morphTargetDictionary),this.material=Array.isArray(e.material)?e.material.slice():e.material,this.geometry=e.geometry,this}computeLineDistances(){let e=this.geometry;if(e.index===null){let t=e.attributes.position,n=[0];for(let e=1,r=t.count;e<r;e++)Wi.fromBufferAttribute(t,e-1),Gi.fromBufferAttribute(t,e),n[e]=n[e-1],n[e]+=Wi.distanceTo(Gi);e.setAttribute(`lineDistance`,new K(n,1))}else L(`Line.computeLineDistances(): Computation only possible with non-indexed BufferGeometry.`);return this}intersectsFrustum(e){return e.intersectsObject(this)}raycast(e,t){let n=this.geometry,r=this.matrixWorld,i=e.params.Line.threshold,a=n.drawRange;if(n.boundingSphere===null&&n.computeBoundingSphere(),Ji.copy(n.boundingSphere),Ji.applyMatrix4(r),Ji.radius+=i,e.ray.intersectsSphere(Ji)===!1)return;Ki.copy(r).invert(),qi.copy(e.ray).applyMatrix4(Ki);let o=i/((this.scale.x+this.scale.y+this.scale.z)/3),s=o*o,c=this.isLineSegments?2:1,l=n.index,u=n.attributes.position;if(l!==null){let n=Math.max(0,a.start),r=Math.min(l.count,a.start+a.count);for(let i=n,a=r-1;i<a;i+=c){let n=l.getX(i),r=l.getX(i+1),a=Qi(this,e,qi,s,n,r,i);a&&t.push(a)}if(this.isLineLoop){let i=l.getX(r-1),a=l.getX(n),o=Qi(this,e,qi,s,i,a,r-1);o&&t.push(o)}}else{let n=Math.max(0,a.start),r=Math.min(u.count,a.start+a.count);for(let i=n,a=r-1;i<a;i+=c){let n=Qi(this,e,qi,s,i,i+1,i);n&&t.push(n)}if(this.isLineLoop){let i=Qi(this,e,qi,s,r-1,n,r-1);i&&t.push(i)}}}updateMorphTargets(){let e=this.geometry.morphAttributes,t=Object.keys(e);if(t.length>0){let n=e[t[0]];if(n!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let e=0,t=n.length;e<t;e++){let t=n[e].name||String(e);this.morphTargetInfluences.push(0),this.morphTargetDictionary[t]=e}}}}};function Qi(e,t,n,r,i,a,o){let s=e.geometry.attributes.position;if(Wi.fromBufferAttribute(s,i),Gi.fromBufferAttribute(s,a),n.distanceSqToSegment(Wi,Gi,Yi,Xi)>r)return;Yi.applyMatrix4(e.matrixWorld);let c=t.ray.origin.distanceTo(Yi);if(!(c<t.near||c>t.far))return{distance:c,point:Xi.clone().applyMatrix4(e.matrixWorld),index:o,face:null,faceIndex:null,barycoord:null,object:e}}var $i=new V,ea=new V,ta=class extends Zi{constructor(e,t){super(e,t),this.isLineSegments=!0,this.type=`LineSegments`}computeLineDistances(){let e=this.geometry;if(e.index===null){let t=e.attributes.position,n=[];for(let e=0,r=t.count;e<r;e+=2)$i.fromBufferAttribute(t,e),ea.fromBufferAttribute(t,e+1),n[e]=e===0?0:n[e-1],n[e+1]=n[e]+$i.distanceTo(ea);e.setAttribute(`lineDistance`,new K(n,1))}else L(`LineSegments.computeLineDistances(): Computation only possible with non-indexed BufferGeometry.`);return this}},na=class extends Zi{constructor(e,t){super(e,t),this.isLineLoop=!0,this.type=`LineLoop`}},ra=class extends qr{constructor(e){super(),this.isPointsMaterial=!0,this.type=`PointsMaterial`,this.color=new W(16777215),this.map=null,this.alphaMap=null,this.size=1,this.sizeAttenuation=!0,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.alphaMap=e.alphaMap,this.size=e.size,this.sizeAttenuation=e.sizeAttenuation,this.fog=e.fog,this}},ia=new H,aa=new Qr,oa=new kr,sa=new V,ca=class extends jn{constructor(e=new Lr,t=new ra){super(),this.isPoints=!0,this.type=`Points`,this.geometry=e,this.material=t,this.morphTargetDictionary=void 0,this.morphTargetInfluences=void 0,this.updateMorphTargets()}copy(e,t){return super.copy(e,t),this.morphTargetInfluences=e.morphTargetInfluences===void 0?void 0:e.morphTargetInfluences.slice(),this.morphTargetDictionary=e.morphTargetDictionary===void 0?void 0:Object.assign({},e.morphTargetDictionary),this.material=Array.isArray(e.material)?e.material.slice():e.material,this.geometry=e.geometry,this}intersectsFrustum(e){return e.intersectsObject(this)}raycast(e,t){let n=this.geometry,r=this.matrixWorld,i=e.params.Points.threshold,a=n.drawRange;if(n.boundingSphere===null&&n.computeBoundingSphere(),oa.copy(n.boundingSphere),oa.applyMatrix4(r),oa.radius+=i,e.ray.intersectsSphere(oa)===!1)return;ia.copy(r).invert(),aa.copy(e.ray).applyMatrix4(ia);let o=i/((this.scale.x+this.scale.y+this.scale.z)/3),s=o*o,c=n.index,l=n.attributes.position;if(c!==null){let n=Math.max(0,a.start),i=Math.min(c.count,a.start+a.count);for(let a=n,o=i;a<o;a++){let n=c.getX(a);sa.fromBufferAttribute(l,n),la(sa,n,s,r,e,t,this)}}else{let n=Math.max(0,a.start),i=Math.min(l.count,a.start+a.count);for(let a=n,o=i;a<o;a++)sa.fromBufferAttribute(l,a),la(sa,a,s,r,e,t,this)}}updateMorphTargets(){let e=this.geometry.morphAttributes,t=Object.keys(e);if(t.length>0){let n=e[t[0]];if(n!==void 0){this.morphTargetInfluences=[],this.morphTargetDictionary={};for(let e=0,t=n.length;e<t;e++){let t=n[e].name||String(e);this.morphTargetInfluences.push(0),this.morphTargetDictionary[t]=e}}}}};function la(e,t,n,r,i,a,o){let s=aa.distanceSqToPoint(e);if(s<n){let n=new V;aa.closestPointToPoint(e,n),n.applyMatrix4(r);let c=i.ray.origin.distanceTo(n);if(c<i.near||c>i.far)return;a.push({distance:c,distanceToRay:Math.sqrt(s),point:n,index:t,face:null,faceIndex:null,barycoord:null,object:o})}}var ua=class extends Qt{constructor(e=[],t=301,n,r,i,a,o,s,c,l){super(e,t,n,r,i,a,o,s,c,l),this.isCubeTexture=!0,this.flipY=!1}get images(){return this.image}set images(e){this.image=e}},da=class extends Qt{constructor(e,t,n,r,i,a,o,s,c){super(e,t,n,r,i,a,o,s,c),this.isCanvasTexture=!0,this.needsUpdate=!0}},fa=class extends Qt{constructor(e,t,n=h,r,a,o,s=i,c=i,l,u=E,d=1){if(u!==1026&&u!==1027)throw Error(`THREE.DepthTexture: format must be either THREE.DepthFormat or THREE.DepthStencilFormat`);super({width:e,height:t,depth:d},r,a,o,s,c,u,n,l),this.isDepthTexture=!0,this.flipY=!1,this.generateMipmaps=!1,this.compareFunction=null}copy(e){return super.copy(e),this.source=new Jt(Object.assign({},e.image)),this.compareFunction=e.compareFunction,this}toJSON(e){let t=super.toJSON(e);return t.compareFunction=this.compareFunction,t}},pa=class extends fa{constructor(e,t=h,n=301,r,a,o=i,s=i,c,l=E){let u={width:e,height:e,depth:1},d=[u,u,u,u,u,u];super(e,e,t,n,r,a,o,s,c,l),this.image=d,this.isCubeDepthTexture=!0,this.isCubeTexture=!0}get images(){return this.image}set images(e){this.image=e}},ma=class extends Qt{constructor(e=null){super(),this.sourceTexture=e,this.isExternalTexture=!0}copy(e){return super.copy(e),this.sourceTexture=e.sourceTexture,this}},J=class e extends Lr{constructor(e=1,t=1,n=1,r=1,i=1,a=1){super(),this.type=`BoxGeometry`,this.parameters={width:e,height:t,depth:n,widthSegments:r,heightSegments:i,depthSegments:a};let o=this;r=Math.floor(r),i=Math.floor(i),a=Math.floor(a);let s=[],c=[],l=[],u=[],d=0,f=0;p(`z`,`y`,`x`,-1,-1,n,t,e,a,i,0),p(`z`,`y`,`x`,1,-1,n,t,-e,a,i,1),p(`x`,`z`,`y`,1,1,e,n,t,r,a,2),p(`x`,`z`,`y`,1,-1,e,n,-t,r,a,3),p(`x`,`y`,`z`,1,-1,e,t,n,r,i,4),p(`x`,`y`,`z`,-1,-1,e,t,-n,r,i,5),this.setIndex(s),this.setAttribute(`position`,new K(c,3)),this.setAttribute(`normal`,new K(l,3)),this.setAttribute(`uv`,new K(u,2));function p(e,t,n,r,i,a,p,m,h,g,_){let v=a/h,y=p/g,b=a/2,x=p/2,S=m/2,C=h+1,w=g+1,T=0,E=0,D=new V;for(let a=0;a<w;a++){let o=a*y-x;for(let s=0;s<C;s++)D[e]=(s*v-b)*r,D[t]=o*i,D[n]=S,c.push(D.x,D.y,D.z),D[e]=0,D[t]=0,D[n]=m>0?1:-1,l.push(D.x,D.y,D.z),u.push(s/h),u.push(1-a/g),T+=1}for(let e=0;e<g;e++)for(let t=0;t<h;t++){let n=d+t+C*e,r=d+t+C*(e+1),i=d+(t+1)+C*(e+1),a=d+(t+1)+C*e;s.push(n,r,a),s.push(r,i,a),E+=6}o.addGroup(f,E,_),f+=E,d+=T}}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.width,t.height,t.depth,t.widthSegments,t.heightSegments,t.depthSegments)}},Y=class e extends Lr{constructor(e=1,t=1,n=1,r=32,i=1,a=!1,o=0,s=Math.PI*2){super(),this.type=`CylinderGeometry`,this.parameters={radiusTop:e,radiusBottom:t,height:n,radialSegments:r,heightSegments:i,openEnded:a,thetaStart:o,thetaLength:s};let c=this;r=Math.floor(r),i=Math.floor(i);let l=[],u=[],d=[],f=[],p=0,m=[],h=n/2,g=0;_(),a===!1&&(e>0&&v(!0),t>0&&v(!1)),this.setIndex(l),this.setAttribute(`position`,new K(u,3)),this.setAttribute(`normal`,new K(d,3)),this.setAttribute(`uv`,new K(f,2));function _(){let a=new V,_=new V,v=0,y=(t-e)/n;for(let c=0;c<=i;c++){let l=[],g=c/i,v=g*(t-e)+e;for(let e=0;e<=r;e++){let t=e/r,i=t*s+o,c=Math.sin(i),m=Math.cos(i);_.x=v*c,_.y=-g*n+h,_.z=v*m,u.push(_.x,_.y,_.z),a.set(c,y,m).normalize(),d.push(a.x,a.y,a.z),f.push(t,1-g),l.push(p++)}m.push(l)}for(let n=0;n<r;n++)for(let r=0;r<i;r++){let a=m[r][n],o=m[r+1][n],s=m[r+1][n+1],c=m[r][n+1];(e>0||r!==0)&&(l.push(a,o,c),v+=3),(t>0||r!==i-1)&&(l.push(o,s,c),v+=3)}c.addGroup(g,v,0),g+=v}function v(n){let i=p,a=new B,m=new V,_=0,v=n===!0?e:t,y=n===!0?1:-1;for(let e=1;e<=r;e++)u.push(0,h*y,0),d.push(0,y,0),f.push(.5,.5),p++;let b=p;for(let e=0;e<=r;e++){let t=e/r*s+o,n=Math.cos(t),i=Math.sin(t);m.x=v*i,m.y=h*y,m.z=v*n,u.push(m.x,m.y,m.z),d.push(0,y,0),a.x=n*.5+.5,a.y=i*.5*y+.5,f.push(a.x,a.y),p++}for(let e=0;e<r;e++){let t=i+e,r=b+e;n===!0?l.push(r,r+1,t):l.push(r+1,r,t),_+=3}c.addGroup(g,_,n===!0?1:2),g+=_}}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.radiusTop,t.radiusBottom,t.height,t.radialSegments,t.heightSegments,t.openEnded,t.thetaStart,t.thetaLength)}},ha=class e extends Y{constructor(e=1,t=1,n=32,r=1,i=!1,a=0,o=Math.PI*2){super(0,e,t,n,r,i,a,o),this.type=`ConeGeometry`,this.parameters={radius:e,height:t,radialSegments:n,heightSegments:r,openEnded:i,thetaStart:a,thetaLength:o}}static fromJSON(t){return new e(t.radius,t.height,t.radialSegments,t.heightSegments,t.openEnded,t.thetaStart,t.thetaLength)}},ga=class e extends Lr{constructor(e=[],t=[],n=1,r=0){super(),this.type=`PolyhedronGeometry`,this.parameters={vertices:e,indices:t,radius:n,detail:r};let i=[],a=[];o(r),c(n),l(),this.setAttribute(`position`,new K(i,3)),this.setAttribute(`normal`,new K(i.slice(),3)),this.setAttribute(`uv`,new K(a,2)),r===0?this.computeVertexNormals():this.normalizeNormals();function o(e){let n=new V,r=new V,i=new V;for(let a=0;a<t.length;a+=3)f(t[a+0],n),f(t[a+1],r),f(t[a+2],i),s(n,r,i,e)}function s(e,t,n,r){let i=r+1,a=[];for(let r=0;r<=i;r++){a[r]=[];let o=e.clone().lerp(n,r/i),s=t.clone().lerp(n,r/i),c=i-r;for(let e=0;e<=c;e++)e===0&&r===i?a[r][e]=o:a[r][e]=o.clone().lerp(s,e/c)}for(let e=0;e<i;e++)for(let t=0;t<2*(i-e)-1;t++){let n=Math.floor(t/2);t%2==0?(d(a[e][n+1]),d(a[e+1][n]),d(a[e][n])):(d(a[e][n+1]),d(a[e+1][n+1]),d(a[e+1][n]))}}function c(e){let t=new V;for(let n=0;n<i.length;n+=3)t.x=i[n+0],t.y=i[n+1],t.z=i[n+2],t.normalize().multiplyScalar(e),i[n+0]=t.x,i[n+1]=t.y,i[n+2]=t.z}function l(){let e=new V;for(let t=0;t<i.length;t+=3){e.x=i[t+0],e.y=i[t+1],e.z=i[t+2];let n=h(e)/2/Math.PI+.5,r=g(e)/Math.PI+.5;a.push(n,1-r)}p(),u()}function u(){for(let e=0;e<a.length;e+=6){let t=a[e+0],n=a[e+2],r=a[e+4];Math.max(t,n,r)>.9&&Math.min(t,n,r)<.1&&(t<.2&&(a[e+0]+=1),n<.2&&(a[e+2]+=1),r<.2&&(a[e+4]+=1))}}function d(e){i.push(e.x,e.y,e.z)}function f(t,n){let r=t*3;n.x=e[r+0],n.y=e[r+1],n.z=e[r+2]}function p(){let e=new V,t=new V,n=new V,r=new V,o=new B,s=new B,c=new B;for(let l=0,u=0;l<i.length;l+=9,u+=6){e.set(i[l+0],i[l+1],i[l+2]),t.set(i[l+3],i[l+4],i[l+5]),n.set(i[l+6],i[l+7],i[l+8]),o.set(a[u+0],a[u+1]),s.set(a[u+2],a[u+3]),c.set(a[u+4],a[u+5]),r.copy(e).add(t).add(n).divideScalar(3);let d=h(r);m(o,u+0,e,d),m(s,u+2,t,d),m(c,u+4,n,d)}}function m(e,t,n,r){r<0&&e.x===1&&(a[t]=e.x-1),n.x===0&&n.z===0&&(a[t]=r/2/Math.PI+.5)}function h(e){return Math.atan2(e.z,-e.x)}function g(e){return Math.atan2(-e.y,Math.sqrt(e.x*e.x+e.z*e.z))}}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.vertices,t.indices,t.radius,t.detail)}},_a=class e extends ga{constructor(e=1,t=0){let n=(1+Math.sqrt(5))/2,r=1/n,i=[-1,-1,-1,-1,-1,1,-1,1,-1,-1,1,1,1,-1,-1,1,-1,1,1,1,-1,1,1,1,0,-r,-n,0,-r,n,0,r,-n,0,r,n,-r,-n,0,-r,n,0,r,-n,0,r,n,0,-n,0,-r,n,0,-r,-n,0,r,n,0,r];super(i,[3,11,7,3,7,15,3,15,13,7,19,17,7,17,6,7,6,15,17,4,8,17,8,10,17,10,6,8,0,16,8,16,2,8,2,10,0,12,1,0,1,18,0,18,16,6,10,2,6,2,13,6,13,15,2,16,18,2,18,3,2,3,13,18,1,9,18,9,11,18,11,3,4,14,12,4,12,0,4,0,8,11,9,5,11,5,19,11,19,7,19,5,14,19,14,4,19,4,17,1,12,14,1,14,5,1,5,9],e,t),this.type=`DodecahedronGeometry`,this.parameters={radius:e,detail:t}}static fromJSON(t){return new e(t.radius,t.detail)}},va=class{constructor(){this.type=`Curve`,this.arcLengthDivisions=200,this.needsUpdate=!1,this.cacheArcLengths=null}getPoint(){L(`Curve: .getPoint() not implemented.`)}getPointAt(e,t){let n=this.getUtoTmapping(e);return this.getPoint(n,t)}getPoints(e=5){let t=[];for(let n=0;n<=e;n++)t.push(this.getPoint(n/e));return t}getSpacedPoints(e=5){let t=[];for(let n=0;n<=e;n++)t.push(this.getPointAt(n/e));return t}getLength(){let e=this.getLengths();return e[e.length-1]}getLengths(e=this.arcLengthDivisions){if(this.cacheArcLengths&&this.cacheArcLengths.length===e+1&&!this.needsUpdate)return this.cacheArcLengths;this.needsUpdate=!1;let t=[],n,r=this.getPoint(0),i=0;t.push(0);for(let a=1;a<=e;a++)n=this.getPoint(a/e),i+=n.distanceTo(r),t.push(i),r=n;return this.cacheArcLengths=t,t}updateArcLengths(){this.needsUpdate=!0,this.getLengths()}getUtoTmapping(e,t=null){let n=this.getLengths(),r=0,i=n.length,a;a=t||e*n[i-1];let o=0,s=i-1,c;for(;o<=s;)if(r=Math.floor(o+(s-o)/2),c=n[r]-a,c<0)o=r+1;else if(c>0)s=r-1;else{s=r;break}if(r=s,n[r]===a)return r/(i-1);let l=n[r],u=n[r+1]-l,d=(a-l)/u;return(r+d)/(i-1)}getTangent(e,t){let n=1e-4,r=e-n,i=e+n;r<0&&(r=0),i>1&&(i=1);let a=this.getPoint(r),o=this.getPoint(i),s=t||(a.isVector2?new B:new V);return s.copy(o).sub(a).normalize(),s}getTangentAt(e,t){let n=this.getUtoTmapping(e);return this.getTangent(n,t)}computeFrenetFrames(e,t=!1){let n=new V,r=[],i=[],a=[],o=new V,s=new H;for(let t=0;t<=e;t++){let n=t/e;r[t]=this.getTangentAt(n,new V)}i[0]=new V,a[0]=new V;let c=Number.MAX_VALUE,l=Math.abs(r[0].x),u=Math.abs(r[0].y),d=Math.abs(r[0].z);l<=c&&(c=l,n.set(1,0,0)),u<=c&&(c=u,n.set(0,1,0)),d<=c&&n.set(0,0,1),o.crossVectors(r[0],n).normalize(),i[0].crossVectors(r[0],o),a[0].crossVectors(r[0],i[0]);for(let t=1;t<=e;t++){if(i[t]=i[t-1].clone(),a[t]=a[t-1].clone(),o.crossVectors(r[t-1],r[t]),o.length()>2**-52){o.normalize();let e=Math.acos(z(r[t-1].dot(r[t]),-1,1));i[t].applyMatrix4(s.makeRotationAxis(o,e))}a[t].crossVectors(r[t],i[t])}if(t===!0){let t=Math.acos(z(i[0].dot(i[e]),-1,1));t/=e,r[0].dot(o.crossVectors(i[0],i[e]))>0&&(t=-t);for(let n=1;n<=e;n++)i[n].applyMatrix4(s.makeRotationAxis(r[n],t*n)),a[n].crossVectors(r[n],i[n])}return{tangents:r,normals:i,binormals:a}}clone(){return new this.constructor().copy(this)}copy(e){return this.arcLengthDivisions=e.arcLengthDivisions,this.cacheArcLengths=null,this}toJSON(){let e={metadata:{version:4.7,type:`Curve`,generator:`Curve.toJSON`}};return e.arcLengthDivisions=this.arcLengthDivisions,e.type=this.type,e}fromJSON(e){return this.arcLengthDivisions=e.arcLengthDivisions,this.cacheArcLengths=null,this}},ya=class extends va{constructor(e=0,t=0,n=1,r=1,i=0,a=Math.PI*2,o=!1,s=0){super(),this.isEllipseCurve=!0,this.type=`EllipseCurve`,this.aX=e,this.aY=t,this.xRadius=n,this.yRadius=r,this.aStartAngle=i,this.aEndAngle=a,this.aClockwise=o,this.aRotation=s}getPoint(e,t=new B){let n=t,r=Math.PI*2,i=this.aEndAngle-this.aStartAngle,a=Math.abs(i)<2**-52;for(;i<0;)i+=r;for(;i>r;)i-=r;i<2**-52&&(i=a?0:r),this.aClockwise===!0&&!a&&(i===r?i=-r:i-=r);let o=this.aStartAngle+e*i,s=this.aX+this.xRadius*Math.cos(o),c=this.aY+this.yRadius*Math.sin(o);if(this.aRotation!==0){let e=Math.cos(this.aRotation),t=Math.sin(this.aRotation),n=s-this.aX,r=c-this.aY;s=n*e-r*t+this.aX,c=n*t+r*e+this.aY}return n.set(s,c)}copy(e){return super.copy(e),this.aX=e.aX,this.aY=e.aY,this.xRadius=e.xRadius,this.yRadius=e.yRadius,this.aStartAngle=e.aStartAngle,this.aEndAngle=e.aEndAngle,this.aClockwise=e.aClockwise,this.aRotation=e.aRotation,this}toJSON(){let e=super.toJSON();return e.aX=this.aX,e.aY=this.aY,e.xRadius=this.xRadius,e.yRadius=this.yRadius,e.aStartAngle=this.aStartAngle,e.aEndAngle=this.aEndAngle,e.aClockwise=this.aClockwise,e.aRotation=this.aRotation,e}fromJSON(e){return super.fromJSON(e),this.aX=e.aX,this.aY=e.aY,this.xRadius=e.xRadius,this.yRadius=e.yRadius,this.aStartAngle=e.aStartAngle,this.aEndAngle=e.aEndAngle,this.aClockwise=e.aClockwise,this.aRotation=e.aRotation,this}},ba=class extends ya{constructor(e,t,n,r,i,a){super(e,t,n,n,r,i,a),this.isArcCurve=!0,this.type=`ArcCurve`}};function xa(){let e=0,t=0,n=0,r=0;function i(i,a,o,s){e=i,t=o,n=-3*i+3*a-2*o-s,r=2*i-2*a+o+s}return{initCatmullRom:function(e,t,n,r,a){i(t,n,a*(n-e),a*(r-t))},initNonuniformCatmullRom:function(e,t,n,r,a,o,s){let c=(t-e)/a-(n-e)/(a+o)+(n-t)/o,l=(n-t)/o-(r-t)/(o+s)+(r-n)/s;c*=o,l*=o,i(t,n,c,l)},calc:function(i){let a=i*i,o=a*i;return e+t*i+n*a+r*o}}}var Sa=new V,Ca=new V,wa=new xa,Ta=new xa,Ea=new xa,Da=class extends va{constructor(e=[],t=!1,n=`centripetal`,r=.5){super(),this.isCatmullRomCurve3=!0,this.type=`CatmullRomCurve3`,this.points=e,this.closed=t,this.curveType=n,this.tension=r}getPoint(e,t=new V){let n=t,r=this.points,i=r.length,a=(i-+!this.closed)*e,o=Math.floor(a),s=a-o;this.closed?o+=o>0?0:(Math.floor(Math.abs(o)/i)+1)*i:s===0&&o===i-1&&(o=i-2,s=1);let c,l;this.closed||o>0?c=r[(o-1)%i]:(Ca.subVectors(r[0],r[1]).add(r[0]),c=Ca);let u=r[o%i],d=r[(o+1)%i];if(this.closed||o+2<i?l=r[(o+2)%i]:(Sa.subVectors(r[i-1],r[i-2]).add(r[i-1]),l=Sa),this.curveType===`centripetal`||this.curveType===`chordal`){let e=this.curveType===`chordal`?.5:.25,t=c.distanceToSquared(u)**+e,n=u.distanceToSquared(d)**+e,r=d.distanceToSquared(l)**+e;n<1e-4&&(n=1),t<1e-4&&(t=n),r<1e-4&&(r=n),wa.initNonuniformCatmullRom(c.x,u.x,d.x,l.x,t,n,r),Ta.initNonuniformCatmullRom(c.y,u.y,d.y,l.y,t,n,r),Ea.initNonuniformCatmullRom(c.z,u.z,d.z,l.z,t,n,r)}else this.curveType===`catmullrom`&&(wa.initCatmullRom(c.x,u.x,d.x,l.x,this.tension),Ta.initCatmullRom(c.y,u.y,d.y,l.y,this.tension),Ea.initCatmullRom(c.z,u.z,d.z,l.z,this.tension));return n.set(wa.calc(s),Ta.calc(s),Ea.calc(s)),n}copy(e){super.copy(e),this.points=[];for(let t=0,n=e.points.length;t<n;t++){let n=e.points[t];this.points.push(n.clone())}return this.closed=e.closed,this.curveType=e.curveType,this.tension=e.tension,this}toJSON(){let e=super.toJSON();e.points=[];for(let t=0,n=this.points.length;t<n;t++){let n=this.points[t];e.points.push(n.toArray())}return e.closed=this.closed,e.curveType=this.curveType,e.tension=this.tension,e}fromJSON(e){super.fromJSON(e),this.points=[];for(let t=0,n=e.points.length;t<n;t++){let n=e.points[t];this.points.push(new V().fromArray(n))}return this.closed=e.closed,this.curveType=e.curveType,this.tension=e.tension,this}};function Oa(e,t,n,r,i){let a=(r-t)*.5,o=(i-n)*.5,s=e*e,c=e*s;return(2*n-2*r+a+o)*c+(-3*n+3*r-2*a-o)*s+a*e+n}function ka(e,t){let n=1-e;return n*n*t}function Aa(e,t){return 2*(1-e)*e*t}function ja(e,t){return e*e*t}function Ma(e,t,n,r){return ka(e,t)+Aa(e,n)+ja(e,r)}function Na(e,t){let n=1-e;return n*n*n*t}function Pa(e,t){let n=1-e;return 3*n*n*e*t}function Fa(e,t){return 3*(1-e)*e*e*t}function Ia(e,t){return e*e*e*t}function La(e,t,n,r,i){return Na(e,t)+Pa(e,n)+Fa(e,r)+Ia(e,i)}var Ra=class extends va{constructor(e=new B,t=new B,n=new B,r=new B){super(),this.isCubicBezierCurve=!0,this.type=`CubicBezierCurve`,this.v0=e,this.v1=t,this.v2=n,this.v3=r}getPoint(e,t=new B){let n=t,r=this.v0,i=this.v1,a=this.v2,o=this.v3;return n.set(La(e,r.x,i.x,a.x,o.x),La(e,r.y,i.y,a.y,o.y)),n}copy(e){return super.copy(e),this.v0.copy(e.v0),this.v1.copy(e.v1),this.v2.copy(e.v2),this.v3.copy(e.v3),this}toJSON(){let e=super.toJSON();return e.v0=this.v0.toArray(),e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e.v3=this.v3.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v0.fromArray(e.v0),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this.v3.fromArray(e.v3),this}},za=class extends va{constructor(e=new V,t=new V,n=new V,r=new V){super(),this.isCubicBezierCurve3=!0,this.type=`CubicBezierCurve3`,this.v0=e,this.v1=t,this.v2=n,this.v3=r}getPoint(e,t=new V){let n=t,r=this.v0,i=this.v1,a=this.v2,o=this.v3;return n.set(La(e,r.x,i.x,a.x,o.x),La(e,r.y,i.y,a.y,o.y),La(e,r.z,i.z,a.z,o.z)),n}copy(e){return super.copy(e),this.v0.copy(e.v0),this.v1.copy(e.v1),this.v2.copy(e.v2),this.v3.copy(e.v3),this}toJSON(){let e=super.toJSON();return e.v0=this.v0.toArray(),e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e.v3=this.v3.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v0.fromArray(e.v0),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this.v3.fromArray(e.v3),this}},Ba=class extends va{constructor(e=new B,t=new B){super(),this.isLineCurve=!0,this.type=`LineCurve`,this.v1=e,this.v2=t}getPoint(e,t=new B){let n=t;return e===1?n.copy(this.v2):(n.copy(this.v2).sub(this.v1),n.multiplyScalar(e).add(this.v1)),n}getPointAt(e,t){return this.getPoint(e,t)}getTangent(e,t=new B){return t.subVectors(this.v2,this.v1).normalize()}getTangentAt(e,t){return this.getTangent(e,t)}copy(e){return super.copy(e),this.v1.copy(e.v1),this.v2.copy(e.v2),this}toJSON(){let e=super.toJSON();return e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this}},Va=class extends va{constructor(e=new V,t=new V){super(),this.isLineCurve3=!0,this.type=`LineCurve3`,this.v1=e,this.v2=t}getPoint(e,t=new V){let n=t;return e===1?n.copy(this.v2):(n.copy(this.v2).sub(this.v1),n.multiplyScalar(e).add(this.v1)),n}getPointAt(e,t){return this.getPoint(e,t)}getTangent(e,t=new V){return t.subVectors(this.v2,this.v1).normalize()}getTangentAt(e,t){return this.getTangent(e,t)}copy(e){return super.copy(e),this.v1.copy(e.v1),this.v2.copy(e.v2),this}toJSON(){let e=super.toJSON();return e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this}},Ha=class extends va{constructor(e=new B,t=new B,n=new B){super(),this.isQuadraticBezierCurve=!0,this.type=`QuadraticBezierCurve`,this.v0=e,this.v1=t,this.v2=n}getPoint(e,t=new B){let n=t,r=this.v0,i=this.v1,a=this.v2;return n.set(Ma(e,r.x,i.x,a.x),Ma(e,r.y,i.y,a.y)),n}copy(e){return super.copy(e),this.v0.copy(e.v0),this.v1.copy(e.v1),this.v2.copy(e.v2),this}toJSON(){let e=super.toJSON();return e.v0=this.v0.toArray(),e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v0.fromArray(e.v0),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this}},Ua=class extends va{constructor(e=new V,t=new V,n=new V){super(),this.isQuadraticBezierCurve3=!0,this.type=`QuadraticBezierCurve3`,this.v0=e,this.v1=t,this.v2=n}getPoint(e,t=new V){let n=t,r=this.v0,i=this.v1,a=this.v2;return n.set(Ma(e,r.x,i.x,a.x),Ma(e,r.y,i.y,a.y),Ma(e,r.z,i.z,a.z)),n}copy(e){return super.copy(e),this.v0.copy(e.v0),this.v1.copy(e.v1),this.v2.copy(e.v2),this}toJSON(){let e=super.toJSON();return e.v0=this.v0.toArray(),e.v1=this.v1.toArray(),e.v2=this.v2.toArray(),e}fromJSON(e){return super.fromJSON(e),this.v0.fromArray(e.v0),this.v1.fromArray(e.v1),this.v2.fromArray(e.v2),this}},Wa=class extends va{constructor(e=[]){super(),this.isSplineCurve=!0,this.type=`SplineCurve`,this.points=e}getPoint(e,t=new B){let n=t,r=this.points,i=(r.length-1)*e,a=Math.floor(i),o=i-a,s=r[a===0?a:a-1],c=r[a],l=r[a>r.length-2?r.length-1:a+1],u=r[a>r.length-3?r.length-1:a+2];return n.set(Oa(o,s.x,c.x,l.x,u.x),Oa(o,s.y,c.y,l.y,u.y)),n}copy(e){super.copy(e),this.points=[];for(let t=0,n=e.points.length;t<n;t++){let n=e.points[t];this.points.push(n.clone())}return this}toJSON(){let e=super.toJSON();e.points=[];for(let t=0,n=this.points.length;t<n;t++){let n=this.points[t];e.points.push(n.toArray())}return e}fromJSON(e){super.fromJSON(e),this.points=[];for(let t=0,n=e.points.length;t<n;t++){let n=e.points[t];this.points.push(new B().fromArray(n))}return this}},Ga=Object.freeze({__proto__:null,ArcCurve:ba,CatmullRomCurve3:Da,CubicBezierCurve:Ra,CubicBezierCurve3:za,EllipseCurve:ya,LineCurve:Ba,LineCurve3:Va,QuadraticBezierCurve:Ha,QuadraticBezierCurve3:Ua,SplineCurve:Wa}),Ka=class extends va{constructor(){super(),this.type=`CurvePath`,this.curves=[],this.autoClose=!1,this.cacheLengths=null}add(e){this.curves.push(e)}closePath(){let e=this.curves[0].getPoint(0),t=this.curves[this.curves.length-1].getPoint(1);if(!e.equals(t)){let n=e.isVector2===!0?`LineCurve`:`LineCurve3`;this.curves.push(new Ga[n](t,e))}return this}getPoint(e,t){let n=e*this.getLength(),r=this.getCurveLengths(),i=0;for(;i<r.length;){if(r[i]>=n){let e=r[i]-n,a=this.curves[i],o=a.getLength(),s=o===0?0:1-e/o;return a.getPointAt(s,t)}i++}return null}getLength(){let e=this.getCurveLengths();return e[e.length-1]}updateArcLengths(){this.needsUpdate=!0,this.cacheLengths=null,this.getCurveLengths()}getCurveLengths(){if(this.cacheLengths&&this.cacheLengths.length===this.curves.length)return this.cacheLengths;let e=[],t=0;for(let n=0,r=this.curves.length;n<r;n++)t+=this.curves[n].getLength(),e.push(t);return this.cacheLengths=e,e}getSpacedPoints(e=40){let t=[];for(let n=0;n<=e;n++)t.push(this.getPoint(n/e));return this.autoClose&&t.push(t[0]),t}getPoints(e=12){let t=[],n;for(let r=0,i=this.curves;r<i.length;r++){let a=i[r],o=a.isEllipseCurve?e*2:a.isLineCurve||a.isLineCurve3?1:a.isSplineCurve?e*a.points.length:e,s=a.getPoints(o);for(let e=0;e<s.length;e++){let r=s[e];n&&n.equals(r)||(t.push(r),n=r)}}return this.autoClose&&t.length>1&&!t[t.length-1].equals(t[0])&&t.push(t[0]),t}copy(e){super.copy(e),this.curves=[];for(let t=0,n=e.curves.length;t<n;t++){let n=e.curves[t];this.curves.push(n.clone())}return this.autoClose=e.autoClose,this.cacheLengths=null,this}toJSON(){let e=super.toJSON();e.autoClose=this.autoClose,e.curves=[];for(let t=0,n=this.curves.length;t<n;t++){let n=this.curves[t];e.curves.push(n.toJSON())}return e}fromJSON(e){super.fromJSON(e),this.autoClose=e.autoClose,this.curves=[];for(let t=0,n=e.curves.length;t<n;t++){let n=e.curves[t];this.curves.push(new Ga[n.type]().fromJSON(n))}return this.cacheLengths=null,this}},qa=class extends Ka{constructor(e){super(),this.type=`Path`,this.currentPoint=new B,e&&this.setFromPoints(e)}setFromPoints(e){this.moveTo(e[0].x,e[0].y);for(let t=1,n=e.length;t<n;t++)this.lineTo(e[t].x,e[t].y);return this}moveTo(e,t){return this.currentPoint.set(e,t),this}lineTo(e,t){let n=new Ba(this.currentPoint.clone(),new B(e,t));return this.curves.push(n),this.currentPoint.set(e,t),this}quadraticCurveTo(e,t,n,r){let i=new Ha(this.currentPoint.clone(),new B(e,t),new B(n,r));return this.curves.push(i),this.currentPoint.set(n,r),this}bezierCurveTo(e,t,n,r,i,a){let o=new Ra(this.currentPoint.clone(),new B(e,t),new B(n,r),new B(i,a));return this.curves.push(o),this.currentPoint.set(i,a),this}splineThru(e){let t=new Wa([this.currentPoint.clone()].concat(e));return this.curves.push(t),this.currentPoint.copy(e[e.length-1]),this}arc(e,t,n,r,i,a){let o=this.currentPoint.x,s=this.currentPoint.y;return this.absarc(e+o,t+s,n,r,i,a),this}absarc(e,t,n,r,i,a){return this.absellipse(e,t,n,n,r,i,a),this}ellipse(e,t,n,r,i,a,o,s){let c=this.currentPoint.x,l=this.currentPoint.y;return this.absellipse(e+c,t+l,n,r,i,a,o,s),this}absellipse(e,t,n,r,i,a,o,s){let c=new ya(e,t,n,r,i,a,o,s);if(this.curves.length>0){let e=c.getPoint(0);e.equals(this.currentPoint)||this.lineTo(e.x,e.y)}this.curves.push(c);let l=c.getPoint(1);return this.currentPoint.copy(l),this}copy(e){return super.copy(e),this.currentPoint.copy(e.currentPoint),this}toJSON(){let e=super.toJSON();return e.currentPoint=this.currentPoint.toArray(),e}fromJSON(e){return super.fromJSON(e),this.currentPoint.fromArray(e.currentPoint),this}},Ja=class extends qa{constructor(e){super(e),this.uuid=dt(),this.type=`Shape`,this.holes=[]}getPointsHoles(e){let t=[];for(let n=0,r=this.holes.length;n<r;n++)t[n]=this.holes[n].getPoints(e);return t}extractPoints(e){return{shape:this.getPoints(e),holes:this.getPointsHoles(e)}}copy(e){super.copy(e),this.holes=[];for(let t=0,n=e.holes.length;t<n;t++){let n=e.holes[t];this.holes.push(n.clone())}return this}toJSON(){let e=super.toJSON();e.uuid=this.uuid,e.holes=[];for(let t=0,n=this.holes.length;t<n;t++){let n=this.holes[t];e.holes.push(n.toJSON())}return e}fromJSON(e){super.fromJSON(e),this.uuid=e.uuid,this.holes=[];for(let t=0,n=e.holes.length;t<n;t++){let n=e.holes[t];this.holes.push(new qa().fromJSON(n))}return this}};function Ya(e,t,n=2){let r=t&&t.length,i=r?t[0]*n:e.length,a=Xa(e,0,i,n,!0),o=[];if(!a||a.next===a.prev)return o;let s,c,l;if(r&&(a=ro(e,t,a,n)),e.length>80*n){s=e[0],c=e[1];let t=s,r=c;for(let a=n;a<i;a+=n){let n=e[a],i=e[a+1];n<s&&(s=n),i<c&&(c=i),n>t&&(t=n),i>r&&(r=i)}l=Math.max(t-s,r-c),l=l===0?0:32767/l}return Qa(a,o,n,s,c,l,0),o}function Xa(e,t,n,r,i){let a;if(i===Oo(e,t,n,r)>0)for(let i=t;i<n;i+=r)a=To(i/r|0,e[i],e[i+1],a);else for(let i=n-r;i>=t;i-=r)a=To(i/r|0,e[i],e[i+1],a);return a&&_o(a,a.next)&&(Eo(a),a=a.next),a}function Za(e,t){if(!e)return e;t||=e;let n=e,r;do if(r=!1,!n.steiner&&(_o(n,n.next)||go(n.prev,n,n.next)===0)){if(Eo(n),n=t=n.prev,n===n.next)break;r=!0}else n=n.next;while(r||n!==t);return t}function Qa(e,t,n,r,i,a,o){if(!e)return;!o&&a&&co(e,r,i,a);let s=e;for(;e.prev!==e.next;){let c=e.prev,l=e.next;if(a?eo(e,r,i,a):$a(e))t.push(c.i,e.i,l.i),Eo(e),e=l.next,s=l.next;else if(e=l,e===s){o?o===1?(e=to(Za(e),t),Qa(e,t,n,r,i,a,2)):o===2&&no(e,t,n,r,i,a):Qa(Za(e),t,n,r,i,a,1);break}}}function $a(e){let t=e.prev,n=e,r=e.next;if(go(t,n,r)>=0)return!1;let i=t.x,a=n.x,o=r.x,s=t.y,c=n.y,l=r.y,u=Math.min(i,a,o),d=Math.min(s,c,l),f=Math.max(i,a,o),p=Math.max(s,c,l),m=r.next;for(;m!==t;){if(m.x>=u&&m.x<=f&&m.y>=d&&m.y<=p&&mo(i,s,a,c,o,l,m.x,m.y)&&go(m.prev,m,m.next)>=0)return!1;m=m.next}return!0}function eo(e,t,n,r){let i=e.prev,a=e,o=e.next;if(go(i,a,o)>=0)return!1;let s=i.x,c=a.x,l=o.x,u=i.y,d=a.y,f=o.y,p=Math.min(s,c,l),m=Math.min(u,d,f),h=Math.max(s,c,l),g=Math.max(u,d,f),_=uo(p,m,t,n,r),v=uo(h,g,t,n,r),y=e.prevZ,b=e.nextZ;for(;y&&y.z>=_&&b&&b.z<=v;){if(y.x>=p&&y.x<=h&&y.y>=m&&y.y<=g&&y!==i&&y!==o&&mo(s,u,c,d,l,f,y.x,y.y)&&go(y.prev,y,y.next)>=0||(y=y.prevZ,b.x>=p&&b.x<=h&&b.y>=m&&b.y<=g&&b!==i&&b!==o&&mo(s,u,c,d,l,f,b.x,b.y)&&go(b.prev,b,b.next)>=0))return!1;b=b.nextZ}for(;y&&y.z>=_;){if(y.x>=p&&y.x<=h&&y.y>=m&&y.y<=g&&y!==i&&y!==o&&mo(s,u,c,d,l,f,y.x,y.y)&&go(y.prev,y,y.next)>=0)return!1;y=y.prevZ}for(;b&&b.z<=v;){if(b.x>=p&&b.x<=h&&b.y>=m&&b.y<=g&&b!==i&&b!==o&&mo(s,u,c,d,l,f,b.x,b.y)&&go(b.prev,b,b.next)>=0)return!1;b=b.nextZ}return!0}function to(e,t){let n=e;do{let r=n.prev,i=n.next.next;!_o(r,i)&&vo(r,n,n.next,i)&&So(r,i)&&So(i,r)&&(t.push(r.i,n.i,i.i),Eo(n),Eo(n.next),n=e=i),n=n.next}while(n!==e);return Za(n)}function no(e,t,n,r,i,a){let o=e;do{let e=o.next.next;for(;e!==o.prev;){if(o.i!==e.i&&ho(o,e)){let s=wo(o,e);o=Za(o,o.next),s=Za(s,s.next),Qa(o,t,n,r,i,a,0),Qa(s,t,n,r,i,a,0);return}e=e.next}o=o.next}while(o!==e)}function ro(e,t,n,r){let i=[];for(let n=0,a=t.length;n<a;n++){let o=Xa(e,t[n]*r,n<a-1?t[n+1]*r:e.length,r,!1);o===o.next&&(o.steiner=!0),i.push(fo(o))}i.sort(io);for(let e=0;e<i.length;e++)n=ao(i[e],n);return n}function io(e,t){let n=e.x-t.x;return n===0&&(n=e.y-t.y,n===0&&(n=(e.next.y-e.y)/(e.next.x-e.x)-(t.next.y-t.y)/(t.next.x-t.x))),n}function ao(e,t){let n=oo(e,t);if(!n)return t;let r=wo(n,e);return Za(r,r.next),Za(n,n.next)}function oo(e,t){let n=t,r=e.x,i=e.y,a=-1/0,o;if(_o(e,n))return n;do{if(_o(e,n.next))return n.next;if(i<=n.y&&i>=n.next.y&&n.next.y!==n.y){let e=n.x+(i-n.y)*(n.next.x-n.x)/(n.next.y-n.y);if(e<=r&&e>a&&(a=e,o=n.x<n.next.x?n:n.next,e===r))return o}n=n.next}while(n!==t);if(!o)return null;let s=o,c=o.x,l=o.y,u=1/0;n=o;do{if(r>=n.x&&n.x>=c&&r!==n.x&&po(i<l?r:a,i,c,l,i<l?a:r,i,n.x,n.y)){let t=Math.abs(i-n.y)/(r-n.x);So(n,e)&&(t<u||t===u&&(n.x>o.x||n.x===o.x&&so(o,n)))&&(o=n,u=t)}n=n.next}while(n!==s);return o}function so(e,t){return go(e.prev,e,t.prev)<0&&go(t.next,e,e.next)<0}function co(e,t,n,r){let i=e;do i.z===0&&(i.z=uo(i.x,i.y,t,n,r)),i.prevZ=i.prev,i.nextZ=i.next,i=i.next;while(i!==e);i.prevZ.nextZ=null,i.prevZ=null,lo(i)}function lo(e){let t,n=1;do{let r=e,i;e=null;let a=null;for(t=0;r;){t++;let o=r,s=0;for(let e=0;e<n&&(s++,o=o.nextZ,o);e++);let c=n;for(;s>0||c>0&&o;)s!==0&&(c===0||!o||r.z<=o.z)?(i=r,r=r.nextZ,s--):(i=o,o=o.nextZ,c--),a?a.nextZ=i:e=i,i.prevZ=a,a=i;r=o}a.nextZ=null,n*=2}while(t>1);return e}function uo(e,t,n,r,i){return e=(e-n)*i|0,t=(t-r)*i|0,e=(e|e<<8)&16711935,e=(e|e<<4)&252645135,e=(e|e<<2)&858993459,e=(e|e<<1)&1431655765,t=(t|t<<8)&16711935,t=(t|t<<4)&252645135,t=(t|t<<2)&858993459,t=(t|t<<1)&1431655765,e|t<<1}function fo(e){let t=e,n=e;do(t.x<n.x||t.x===n.x&&t.y<n.y)&&(n=t),t=t.next;while(t!==e);return n}function po(e,t,n,r,i,a,o,s){return(i-o)*(t-s)>=(e-o)*(a-s)&&(e-o)*(r-s)>=(n-o)*(t-s)&&(n-o)*(a-s)>=(i-o)*(r-s)}function mo(e,t,n,r,i,a,o,s){return(e!==o||t!==s)&&po(e,t,n,r,i,a,o,s)}function ho(e,t){return e.next.i!==t.i&&e.prev.i!==t.i&&!xo(e,t)&&(So(e,t)&&So(t,e)&&Co(e,t)&&(go(e.prev,e,t.prev)||go(e,t.prev,t))||_o(e,t)&&go(e.prev,e,e.next)>0&&go(t.prev,t,t.next)>0)}function go(e,t,n){return(t.y-e.y)*(n.x-t.x)-(t.x-e.x)*(n.y-t.y)}function _o(e,t){return e.x===t.x&&e.y===t.y}function vo(e,t,n,r){let i=bo(go(e,t,n)),a=bo(go(e,t,r)),o=bo(go(n,r,e)),s=bo(go(n,r,t));return!!(i!==a&&o!==s||i===0&&yo(e,n,t)||a===0&&yo(e,r,t)||o===0&&yo(n,e,r)||s===0&&yo(n,t,r))}function yo(e,t,n){return t.x<=Math.max(e.x,n.x)&&t.x>=Math.min(e.x,n.x)&&t.y<=Math.max(e.y,n.y)&&t.y>=Math.min(e.y,n.y)}function bo(e){return e>0?1:e<0?-1:0}function xo(e,t){let n=e;do{if(n.i!==e.i&&n.next.i!==e.i&&n.i!==t.i&&n.next.i!==t.i&&vo(n,n.next,e,t))return!0;n=n.next}while(n!==e);return!1}function So(e,t){return go(e.prev,e,e.next)<0?go(e,t,e.next)>=0&&go(e,e.prev,t)>=0:go(e,t,e.prev)<0||go(e,e.next,t)<0}function Co(e,t){let n=e,r=!1,i=(e.x+t.x)/2,a=(e.y+t.y)/2;do n.y>a!=n.next.y>a&&n.next.y!==n.y&&i<(n.next.x-n.x)*(a-n.y)/(n.next.y-n.y)+n.x&&(r=!r),n=n.next;while(n!==e);return r}function wo(e,t){let n=Do(e.i,e.x,e.y),r=Do(t.i,t.x,t.y),i=e.next,a=t.prev;return e.next=t,t.prev=e,n.next=i,i.prev=n,r.next=n,n.prev=r,a.next=r,r.prev=a,r}function To(e,t,n,r){let i=Do(e,t,n);return r?(i.next=r.next,i.prev=r,r.next.prev=i,r.next=i):(i.prev=i,i.next=i),i}function Eo(e){e.next.prev=e.prev,e.prev.next=e.next,e.prevZ&&(e.prevZ.nextZ=e.nextZ),e.nextZ&&(e.nextZ.prevZ=e.prevZ)}function Do(e,t,n){return{i:e,x:t,y:n,prev:null,next:null,z:0,prevZ:null,nextZ:null,steiner:!1}}function Oo(e,t,n,r){let i=0;for(let a=t,o=n-r;a<n;a+=r)i+=(e[o]-e[a])*(e[a+1]+e[o+1]),o=a;return i}var ko=class{static triangulate(e,t,n=2){return Ya(e,t,n)}},Ao=class e{static area(e){let t=e.length,n=0;for(let r=t-1,i=0;i<t;r=i++)n+=e[r].x*e[i].y-e[i].x*e[r].y;return n*.5}static isClockWise(t){return e.area(t)<0}static triangulateShape(e,t){let n=[],r=[],i=[];jo(e),Mo(n,e);let a=e.length;t.forEach(jo);for(let e=0;e<t.length;e++)r.push(a),a+=t[e].length,Mo(n,t[e]);let o=ko.triangulate(n,r);for(let e=0;e<o.length;e+=3)i.push(o.slice(e,e+3));return i}};function jo(e){let t=e.length;t>2&&e[t-1].equals(e[0])&&e.pop()}function Mo(e,t){for(let n=0;n<t.length;n++)e.push(t[n].x),e.push(t[n].y)}var No=class e extends Lr{constructor(e=new Ja([new B(.5,.5),new B(-.5,.5),new B(-.5,-.5),new B(.5,-.5)]),t={}){super(),this.type=`ExtrudeGeometry`,this.parameters={shapes:e,options:t},e=Array.isArray(e)?e:[e];let n=this,r=[],i=[];for(let t=0,n=e.length;t<n;t++){let n=e[t];a(n)}this.setAttribute(`position`,new K(r,3)),this.setAttribute(`uv`,new K(i,2)),this.computeVertexNormals();function a(e){let a=[],o=t.curveSegments===void 0?12:t.curveSegments,s=t.steps===void 0?1:t.steps,c=t.depth===void 0?1:t.depth,l=t.bevelEnabled===void 0||t.bevelEnabled,u=t.bevelThickness===void 0?.2:t.bevelThickness,d=t.bevelSize===void 0?u-.1:t.bevelSize,f=t.bevelOffset===void 0?0:t.bevelOffset,p=t.bevelSegments===void 0?3:t.bevelSegments,m=t.extrudePath,h=t.UVGenerator===void 0?Po:t.UVGenerator,g,_=!1,v,y,b,x;if(m){g=m.getSpacedPoints(s),_=!0,l=!1;let e=m.isCatmullRomCurve3?m.closed:!1;v=m.computeFrenetFrames(s,e),y=new V,b=new V,x=new V}l||(p=0,u=0,d=0,f=0);let S=e.extractPoints(o),C=S.shape,w=S.holes;if(!Ao.isClockWise(C)){C=C.reverse();for(let e=0,t=w.length;e<t;e++){let t=w[e];Ao.isClockWise(t)&&(w[e]=t.reverse())}}function T(e){let t=e[0];for(let n=1;n<=e.length;n++){let r=n%e.length,i=e[r],a=i.x-t.x,o=i.y-t.y,s=a*a+o*o,c=Math.max(Math.abs(i.x),Math.abs(i.y),Math.abs(t.x),Math.abs(t.y));s<=10000000000000001e-36*c*c?(e.splice(r,1),n--):t=i}}T(C),w.forEach(T);let E=w.length,D=C;for(let e=0;e<E;e++){let t=w[e];C=C.concat(t)}function O(e,t,n){return t||R(`ExtrudeGeometry: vec does not exist`),e.clone().addScaledVector(t,n)}let k=C.length;function A(e,t,n){let r,i,a,o=e.x-t.x,s=e.y-t.y,c=n.x-e.x,l=n.y-e.y,u=o*o+s*s,d=o*l-s*c;if(Math.abs(d)>2**-52){let d=Math.sqrt(u),f=Math.sqrt(c*c+l*l),p=t.x-s/d,m=t.y+o/d,h=n.x-l/f,g=n.y+c/f,_=((h-p)*l-(g-m)*c)/(o*l-s*c);r=p+o*_-e.x,i=m+s*_-e.y;let v=r*r+i*i;if(v<=2)return new B(r,i);a=Math.sqrt(v/2)}else{let e=!1;o>2**-52?c>2**-52&&(e=!0):o<-(2**-52)?c<-(2**-52)&&(e=!0):Math.sign(s)===Math.sign(l)&&(e=!0),e?(r=-s,i=o,a=Math.sqrt(u)):(r=o,i=s,a=Math.sqrt(u/2))}return new B(r/a,i/a)}let ee=[];for(let e=0,t=D.length,n=t-1,r=e+1;e<t;e++,n++,r++)n===t&&(n=0),r===t&&(r=0),ee[e]=A(D[e],D[n],D[r]);let te=[],ne,j=ee.concat();for(let e=0,t=E;e<t;e++){let t=w[e];ne=[];for(let e=0,n=t.length,r=n-1,i=e+1;e<n;e++,r++,i++)r===n&&(r=0),i===n&&(i=0),ne[e]=A(t[e],t[r],t[i]);te.push(ne),j=j.concat(ne)}let re;if(p===0)re=Ao.triangulateShape(D,w);else{let e=[],t=[];for(let n=0;n<p;n++){let r=n/p,i=u*Math.cos(r*Math.PI/2),a=d*Math.sin(r*Math.PI/2)+f;for(let t=0,n=D.length;t<n;t++){let n=O(D[t],ee[t],a);ce(n.x,n.y,-i),r===0&&e.push(n)}for(let e=0,n=E;e<n;e++){let n=w[e];ne=te[e];let o=[];for(let e=0,t=n.length;e<t;e++){let t=O(n[e],ne[e],a);ce(t.x,t.y,-i),r===0&&o.push(t)}r===0&&t.push(o)}}re=Ao.triangulateShape(e,t)}let M=re.length,ie=d+f;for(let e=0;e<k;e++){let t=l?O(C[e],j[e],ie):C[e];_?(b.copy(v.normals[0]).multiplyScalar(t.x),y.copy(v.binormals[0]).multiplyScalar(t.y),x.copy(g[0]).add(b).add(y),ce(x.x,x.y,x.z)):ce(t.x,t.y,0)}for(let e=1;e<=s;e++)for(let t=0;t<k;t++){let n=l?O(C[t],j[t],ie):C[t];_?(b.copy(v.normals[e]).multiplyScalar(n.x),y.copy(v.binormals[e]).multiplyScalar(n.y),x.copy(g[e]).add(b).add(y),ce(x.x,x.y,x.z)):ce(n.x,n.y,c/s*e)}for(let e=p-1;e>=0;e--){let t=e/p,n=u*Math.cos(t*Math.PI/2),r=d*Math.sin(t*Math.PI/2)+f;for(let e=0,t=D.length;e<t;e++){let t=O(D[e],ee[e],r);ce(t.x,t.y,c+n)}for(let e=0,t=w.length;e<t;e++){let t=w[e];ne=te[e];for(let e=0,i=t.length;e<i;e++){let i=O(t[e],ne[e],r);_?ce(i.x,i.y+g[s-1].y,g[s-1].x+n):ce(i.x,i.y,c+n)}}}ae(),oe();function ae(){let e=r.length/3;if(l){let e=0,t=k*e;for(let e=0;e<M;e++){let n=re[e];le(n[2]+t,n[1]+t,n[0]+t)}e=s+p*2,t=k*e;for(let e=0;e<M;e++){let n=re[e];le(n[0]+t,n[1]+t,n[2]+t)}}else{for(let e=0;e<M;e++){let t=re[e];le(t[2],t[1],t[0])}for(let e=0;e<M;e++){let t=re[e];le(t[0]+k*s,t[1]+k*s,t[2]+k*s)}}n.addGroup(e,r.length/3-e,0)}function oe(){let e=r.length/3,t=0;se(D,t),t+=D.length;for(let e=0,n=w.length;e<n;e++){let n=w[e];se(n,t),t+=n.length}n.addGroup(e,r.length/3-e,1)}function se(e,t){let n=e.length;for(;--n>=0;){let r=n,i=n-1;i<0&&(i=e.length-1);for(let e=0,n=s+p*2;e<n;e++){let n=k*e,a=k*(e+1);ue(t+r+n,t+i+n,t+i+a,t+r+a)}}}function ce(e,t,n){a.push(e),a.push(t),a.push(n)}function le(e,t,i){N(e),N(t),N(i);let a=r.length/3,o=h.generateTopUV(n,r,a-3,a-2,a-1);de(o[0]),de(o[1]),de(o[2])}function ue(e,t,i,a){N(e),N(t),N(a),N(t),N(i),N(a);let o=r.length/3,s=h.generateSideWallUV(n,r,o-6,o-3,o-2,o-1);de(s[0]),de(s[1]),de(s[3]),de(s[1]),de(s[2]),de(s[3])}function N(e){r.push(a[e*3+0]),r.push(a[e*3+1]),r.push(a[e*3+2])}function de(e){i.push(e.x),i.push(e.y)}}}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}toJSON(){let e=super.toJSON(),t=this.parameters.shapes,n=this.parameters.options;return Fo(t,n,e)}static fromJSON(t,n){let r=[];for(let e=0,i=t.shapes.length;e<i;e++){let i=n[t.shapes[e]];r.push(i)}let i=t.options.extrudePath;return i!==void 0&&(t.options.extrudePath=new Ga[i.type]().fromJSON(i)),new e(r,t.options)}},Po={generateTopUV:function(e,t,n,r,i){let a=t[n*3],o=t[n*3+1],s=t[r*3],c=t[r*3+1],l=t[i*3],u=t[i*3+1];return[new B(a,o),new B(s,c),new B(l,u)]},generateSideWallUV:function(e,t,n,r,i,a){let o=t[n*3],s=t[n*3+1],c=t[n*3+2],l=t[r*3],u=t[r*3+1],d=t[r*3+2],f=t[i*3],p=t[i*3+1],m=t[i*3+2],h=t[a*3],g=t[a*3+1],_=t[a*3+2];return Math.abs(s-u)<Math.abs(o-l)?[new B(o,1-c),new B(l,1-d),new B(f,1-m),new B(h,1-_)]:[new B(s,1-c),new B(u,1-d),new B(p,1-m),new B(g,1-_)]}};function Fo(e,t,n){if(n.shapes=[],Array.isArray(e))for(let t=0,r=e.length;t<r;t++){let r=e[t];n.shapes.push(r.uuid)}else n.shapes.push(e.uuid);return n.options=Object.assign({},t),t.extrudePath!==void 0&&(n.options.extrudePath=t.extrudePath.toJSON()),n}var Io=class e extends ga{constructor(e=1,t=0){let n=(1+Math.sqrt(5))/2,r=[-1,n,0,1,n,0,-1,-n,0,1,-n,0,0,-1,n,0,1,n,0,-1,-n,0,1,-n,n,0,-1,n,0,1,-n,0,-1,-n,0,1];super(r,[0,11,5,0,5,1,0,1,7,0,7,10,0,10,11,1,5,9,5,11,4,11,10,2,10,7,6,7,1,8,3,9,4,3,4,2,3,2,6,3,6,8,3,8,9,4,9,5,2,4,11,6,2,10,8,6,7,9,8,1],e,t),this.type=`IcosahedronGeometry`,this.parameters={radius:e,detail:t}}static fromJSON(t){return new e(t.radius,t.detail)}},Lo=class e extends Lr{constructor(e=[new B(0,-.5),new B(.5,0),new B(0,.5)],t=12,n=0,r=Math.PI*2){super(),this.type=`LatheGeometry`,this.parameters={points:e,segments:t,phiStart:n,phiLength:r},t=Math.floor(t),r=z(r,0,Math.PI*2);let i=[],a=[],o=[],s=[],c=[],l=1/t,u=new V,d=new B,f=new V,p=new V,m=new V,h=0,g=0;for(let t=0;t<=e.length-1;t++)switch(t){case 0:h=e[t+1].x-e[t].x,g=e[t+1].y-e[t].y,f.x=g*1,f.y=-h,f.z=g*0,m.copy(f),f.normalize(),s.push(f.x,f.y,f.z);break;case e.length-1:m.normalize(),s.push(m.x,m.y,m.z);break;default:h=e[t+1].x-e[t].x,g=e[t+1].y-e[t].y,f.x=g*1,f.y=-h,f.z=g*0,p.copy(f),f.x+=m.x,f.y+=m.y,f.z+=m.z,f.normalize(),s.push(f.x,f.y,f.z),m.copy(p)}for(let i=0;i<=t;i++){let f=n+i*l*r,p=Math.sin(f),m=Math.cos(f);for(let n=0;n<=e.length-1;n++){u.x=e[n].x*p,u.y=e[n].y,u.z=e[n].x*m,a.push(u.x,u.y,u.z),d.x=i/t,d.y=n/(e.length-1),o.push(d.x,d.y);let r=s[3*n+0]*p,l=s[3*n+1],f=s[3*n+0]*m;c.push(r,l,f)}}for(let n=0;n<t;n++)for(let t=0;t<e.length-1;t++){let r=t+n*e.length,a=r,o=r+e.length,s=r+e.length+1,c=r+1;i.push(a,o,c),i.push(s,c,o)}this.setIndex(i),this.setAttribute(`position`,new K(a,3)),this.setAttribute(`uv`,new K(o,2)),this.setAttribute(`normal`,new K(c,3))}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.points,t.segments,t.phiStart,t.phiLength)}},Ro=class e extends ga{constructor(e=1,t=0){super([1,0,0,-1,0,0,0,1,0,0,-1,0,0,0,1,0,0,-1],[0,2,4,0,4,3,0,3,5,0,5,2,1,2,5,1,5,3,1,3,4,1,4,2],e,t),this.type=`OctahedronGeometry`,this.parameters={radius:e,detail:t}}static fromJSON(t){return new e(t.radius,t.detail)}},zo=class e extends Lr{constructor(e=1,t=1,n=1,r=1){super(),this.type=`PlaneGeometry`,this.parameters={width:e,height:t,widthSegments:n,heightSegments:r};let i=e/2,a=t/2,o=Math.floor(n),s=Math.floor(r),c=o+1,l=s+1,u=e/o,d=t/s,f=[],p=[],m=[],h=[];for(let e=0;e<l;e++){let t=e*d-a;for(let n=0;n<c;n++){let r=n*u-i;p.push(r,-t,0),m.push(0,0,1),h.push(n/o),h.push(1-e/s)}}for(let e=0;e<s;e++)for(let t=0;t<o;t++){let n=t+c*e,r=t+c*(e+1),i=t+1+c*(e+1),a=t+1+c*e;f.push(n,r,a),f.push(r,i,a)}this.setIndex(f),this.setAttribute(`position`,new K(p,3)),this.setAttribute(`normal`,new K(m,3)),this.setAttribute(`uv`,new K(h,2))}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.width,t.height,t.widthSegments,t.heightSegments)}},Bo=class e extends Lr{constructor(e=1,t=32,n=16,r=0,i=Math.PI*2,a=0,o=Math.PI){super(),this.type=`SphereGeometry`,this.parameters={radius:e,widthSegments:t,heightSegments:n,phiStart:r,phiLength:i,thetaStart:a,thetaLength:o},t=Math.max(3,Math.floor(t)),n=Math.max(2,Math.floor(n));let s=Math.min(a+o,Math.PI),c=0,l=[],u=new V,d=new V,f=[],p=[],m=[],h=[];for(let f=0;f<=n;f++){let g=[],_=f/n,v=a+_*o,y=e*Math.cos(v),b=Math.sqrt(e*e-y*y),x=0;f===0&&a===0?x=.5/t:f===n&&s===Math.PI&&(x=-.5/t);for(let e=0;e<=t;e++){let n=e/t,a=r+n*i;u.x=-b*Math.cos(a),u.y=y,u.z=b*Math.sin(a),p.push(u.x,u.y,u.z),d.copy(u).normalize(),m.push(d.x,d.y,d.z),h.push(n+x,1-_),g.push(c++)}l.push(g)}for(let e=0;e<n;e++)for(let r=0;r<t;r++){let t=l[e][r+1],i=l[e][r],o=l[e+1][r],c=l[e+1][r+1];(e!==0||a>0)&&f.push(t,i,c),(e!==n-1||s<Math.PI)&&f.push(i,o,c)}this.setIndex(f),this.setAttribute(`position`,new K(p,3)),this.setAttribute(`normal`,new K(m,3)),this.setAttribute(`uv`,new K(h,2))}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.radius,t.widthSegments,t.heightSegments,t.phiStart,t.phiLength,t.thetaStart,t.thetaLength)}},Vo=class e extends Lr{constructor(e=1,t=.4,n=12,r=48,i=Math.PI*2,a=0,o=Math.PI*2){super(),this.type=`TorusGeometry`,this.parameters={radius:e,tube:t,radialSegments:n,tubularSegments:r,arc:i,thetaStart:a,thetaLength:o},n=Math.floor(n),r=Math.floor(r);let s=[],c=[],l=[],u=[],d=new V,f=new V,p=new V;for(let s=0;s<=n;s++){let m=a+s/n*o;for(let a=0;a<=r;a++){let o=a/r*i;f.x=(e+t*Math.cos(m))*Math.cos(o),f.y=(e+t*Math.cos(m))*Math.sin(o),f.z=t*Math.sin(m),c.push(f.x,f.y,f.z),d.x=e*Math.cos(o),d.y=e*Math.sin(o),p.subVectors(f,d).normalize(),l.push(p.x,p.y,p.z),u.push(a/r),u.push(s/n)}}for(let e=1;e<=n;e++)for(let t=1;t<=r;t++){let n=(r+1)*e+t-1,i=(r+1)*(e-1)+t-1,a=(r+1)*(e-1)+t,o=(r+1)*e+t;s.push(n,i,o),s.push(i,a,o)}this.setIndex(s),this.setAttribute(`position`,new K(c,3)),this.setAttribute(`normal`,new K(l,3)),this.setAttribute(`uv`,new K(u,2))}copy(e){return super.copy(e),this.parameters=Object.assign({},e.parameters),this}static fromJSON(t){return new e(t.radius,t.tube,t.radialSegments,t.tubularSegments,t.arc,t.thetaStart,t.thetaLength)}};function Ho(e){let t={};for(let n in e){t[n]={};for(let r in e[n]){let i=e[n][r];if(Wo(i))i.isRenderTargetTexture?(L(`UniformsUtils: Textures of render targets cannot be cloned via cloneUniforms() or mergeUniforms().`),t[n][r]=null):t[n][r]=i.clone();else if(Array.isArray(i)){if(Wo(i[0])){let e=[];for(let t=0,n=i.length;t<n;t++)e[t]=i[t].clone();t[n][r]=e}else t[n][r]=i.slice()}else t[n][r]=i}}return t}function Uo(e){let t={};for(let n=0;n<e.length;n++){let r=Ho(e[n]);for(let e in r)t[e]=r[e]}return t}function Wo(e){return e&&(e.isColor||e.isMatrix3||e.isMatrix4||e.isVector2||e.isVector3||e.isVector4||e.isTexture||e.isQuaternion)}function Go(e){let t=[];for(let n=0;n<e.length;n++)t.push(e[n].clone());return t}function Ko(e){let t=e.getRenderTarget();return t===null?e.outputColorSpace:t.isXRRenderTarget===!0?t.texture.colorSpace:Ht.workingColorSpace}var qo={clone:Ho,merge:Uo},Jo=`void main() {
	gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
}`,Yo=`void main() {
	gl_FragColor = vec4( 1.0, 0.0, 0.0, 1.0 );
}`,Xo=class extends qr{constructor(e){super(),this.isShaderMaterial=!0,this.type=`ShaderMaterial`,this.defines={},this.uniforms={},this.uniformsGroups=[],this.vertexShader=Jo,this.fragmentShader=Yo,this.linewidth=1,this.wireframe=!1,this.wireframeLinewidth=1,this.fog=!1,this.lights=!1,this.clipping=!1,this.forceSinglePass=!0,this.extensions={clipCullDistance:!1,multiDraw:!1},this.defaultAttributeValues={color:[1,1,1],uv:[0,0],uv1:[0,0]},this.index0AttributeName=void 0,this.uniformsNeedUpdate=!1,this.glslVersion=null,e!==void 0&&this.setValues(e)}copy(e){return super.copy(e),this.fragmentShader=e.fragmentShader,this.vertexShader=e.vertexShader,this.uniforms=Ho(e.uniforms),this.uniformsGroups=Go(e.uniformsGroups),this.defines=Object.assign({},e.defines),this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.fog=e.fog,this.lights=e.lights,this.clipping=e.clipping,this.extensions=Object.assign({},e.extensions),this.glslVersion=e.glslVersion,this.defaultAttributeValues=Object.assign({},e.defaultAttributeValues),this.index0AttributeName=e.index0AttributeName,this.uniformsNeedUpdate=e.uniformsNeedUpdate,this}toJSON(e){let t=super.toJSON(e);t.glslVersion=this.glslVersion,t.uniforms={};for(let n in this.uniforms){let r=this.uniforms[n].value;r&&r.isTexture?t.uniforms[n]={type:`t`,value:r.toJSON(e).uuid}:r&&r.isColor?t.uniforms[n]={type:`c`,value:r.getHex()}:r&&r.isVector2?t.uniforms[n]={type:`v2`,value:r.toArray()}:r&&r.isVector3?t.uniforms[n]={type:`v3`,value:r.toArray()}:r&&r.isVector4?t.uniforms[n]={type:`v4`,value:r.toArray()}:r&&r.isMatrix3?t.uniforms[n]={type:`m3`,value:r.toArray()}:r&&r.isMatrix4?t.uniforms[n]={type:`m4`,value:r.toArray()}:t.uniforms[n]={value:r}}Object.keys(this.defines).length>0&&(t.defines=this.defines),t.vertexShader=this.vertexShader,t.fragmentShader=this.fragmentShader,t.lights=this.lights,t.clipping=this.clipping;let n={};for(let e in this.extensions)this.extensions[e]===!0&&(n[e]=!0);return Object.keys(n).length>0&&(t.extensions=n),t}fromJSON(e,t){if(super.fromJSON(e,t),e.uniforms!==void 0)for(let n in e.uniforms){let r=e.uniforms[n];switch(this.uniforms[n]={},r.type){case`t`:this.uniforms[n].value=t[r.value]||null;break;case`c`:this.uniforms[n].value=new W().setHex(r.value);break;case`v2`:this.uniforms[n].value=new B().fromArray(r.value);break;case`v3`:this.uniforms[n].value=new V().fromArray(r.value);break;case`v4`:this.uniforms[n].value=new $t().fromArray(r.value);break;case`m3`:this.uniforms[n].value=new Lt().fromArray(r.value);break;case`m4`:this.uniforms[n].value=new H().fromArray(r.value);break;default:this.uniforms[n].value=r.value}}if(e.defines!==void 0&&(this.defines=e.defines),e.vertexShader!==void 0&&(this.vertexShader=e.vertexShader),e.fragmentShader!==void 0&&(this.fragmentShader=e.fragmentShader),e.glslVersion!==void 0&&(this.glslVersion=e.glslVersion),e.extensions!==void 0)for(let t in e.extensions)this.extensions[t]=e.extensions[t];return e.lights!==void 0&&(this.lights=e.lights),e.clipping!==void 0&&(this.clipping=e.clipping),this}},Zo=class extends Xo{constructor(e){super(e),this.isRawShaderMaterial=!0,this.type=`RawShaderMaterial`}},X=class extends qr{constructor(e){super(),this.isMeshStandardMaterial=!0,this.type=`MeshStandardMaterial`,this.defines={STANDARD:``},this.color=new W(16777215),this.roughness=1,this.metalness=0,this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.emissive=new W(0),this.emissiveIntensity=1,this.emissiveMap=null,this.bumpMap=null,this.bumpScale=1,this.normalMap=null,this.normalMapType=0,this.normalScale=new B(1,1),this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.roughnessMap=null,this.metalnessMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new mn,this.envMapIntensity=1,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap=`round`,this.wireframeLinejoin=`round`,this.flatShading=!1,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.defines={STANDARD:``},this.color.copy(e.color),this.roughness=e.roughness,this.metalness=e.metalness,this.map=e.map,this.lightMap=e.lightMap,this.lightMapIntensity=e.lightMapIntensity,this.aoMap=e.aoMap,this.aoMapIntensity=e.aoMapIntensity,this.emissive.copy(e.emissive),this.emissiveMap=e.emissiveMap,this.emissiveIntensity=e.emissiveIntensity,this.bumpMap=e.bumpMap,this.bumpScale=e.bumpScale,this.normalMap=e.normalMap,this.normalMapType=e.normalMapType,this.normalScale.copy(e.normalScale),this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this.roughnessMap=e.roughnessMap,this.metalnessMap=e.metalnessMap,this.alphaMap=e.alphaMap,this.envMap=e.envMap,this.envMapRotation.copy(e.envMapRotation),this.envMapIntensity=e.envMapIntensity,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.wireframeLinecap=e.wireframeLinecap,this.wireframeLinejoin=e.wireframeLinejoin,this.flatShading=e.flatShading,this.fog=e.fog,this}},Qo=class extends X{constructor(e){super(),this.isMeshPhysicalMaterial=!0,this.defines={STANDARD:``,PHYSICAL:``},this.type=`MeshPhysicalMaterial`,this.anisotropyRotation=0,this.anisotropyMap=null,this.clearcoatMap=null,this.clearcoatRoughness=0,this.clearcoatRoughnessMap=null,this.clearcoatNormalScale=new B(1,1),this.clearcoatNormalMap=null,this.diffuseRoughnessMap=null,this.ior=1.5,Object.defineProperty(this,"reflectivity",{get:function(){return z(2.5*(this.ior-1)/(this.ior+1),0,1)},set:function(e){this.ior=(1+.4*e)/(1-.4*e)}}),this.iridescenceMap=null,this.iridescenceIOR=1.3,this.iridescenceThicknessMinimum=100,this.iridescenceThicknessMaximum=400,this.iridescenceThicknessMap=null,this.sheenColor=new W(0),this.sheenColorMap=null,this.sheenRoughness=1,this.sheenRoughnessMap=null,this.transmissionMap=null,this.thickness=0,this.thicknessMap=null,this.attenuationDistance=1/0,this.attenuationColor=new W(1,1,1),this.specularIntensity=1,this.specularIntensityMap=null,this.specularColor=new W(1,1,1),this.specularColorMap=null,this._anisotropy=0,this._clearcoat=0,this._diffuseRoughness=0,this._dispersion=0,this._iridescence=0,this._retroreflectivity=0,this._sheen=0,this._transmission=0,this.setValues(e)}get anisotropy(){return this._anisotropy}set anisotropy(e){this._anisotropy>0!=e>0&&this.version++,this._anisotropy=e}get clearcoat(){return this._clearcoat}set clearcoat(e){this._clearcoat>0!=e>0&&this.version++,this._clearcoat=e}get diffuseRoughness(){return this._diffuseRoughness}set diffuseRoughness(e){this._diffuseRoughness>0!=e>0&&this.version++,this._diffuseRoughness=e}get iridescence(){return this._iridescence}set iridescence(e){this._iridescence>0!=e>0&&this.version++,this._iridescence=e}get dispersion(){return this._dispersion}set dispersion(e){this._dispersion>0!=e>0&&this.version++,this._dispersion=e}get retroreflectivity(){return this._retroreflectivity}set retroreflectivity(e){this._retroreflectivity>0!=e>0&&this.version++,this._retroreflectivity=e}get sheen(){return this._sheen}set sheen(e){this._sheen>0!=e>0&&this.version++,this._sheen=e}get transmission(){return this._transmission}set transmission(e){this._transmission>0!=e>0&&this.version++,this._transmission=e}get iridescenceThicknessRange(){return rt(`MeshPhysicalMaterial: The "iridescenceThicknessRange" property has been replaced by "iridescenceThicknessMinimum" and "iridescenceThicknessMaximum".`),[this.iridescenceThicknessMinimum,this.iridescenceThicknessMaximum]}set iridescenceThicknessRange(e){rt(`MeshPhysicalMaterial: The "iridescenceThicknessRange" property has been replaced by "iridescenceThicknessMinimum" and "iridescenceThicknessMaximum".`),this.iridescenceThicknessMinimum=e[0],this.iridescenceThicknessMaximum=e[1]}copy(e){return super.copy(e),this.defines={STANDARD:``,PHYSICAL:``},this.anisotropy=e.anisotropy,this.anisotropyRotation=e.anisotropyRotation,this.anisotropyMap=e.anisotropyMap,this.clearcoat=e.clearcoat,this.clearcoatMap=e.clearcoatMap,this.clearcoatRoughness=e.clearcoatRoughness,this.clearcoatRoughnessMap=e.clearcoatRoughnessMap,this.clearcoatNormalMap=e.clearcoatNormalMap,this.clearcoatNormalScale.copy(e.clearcoatNormalScale),this.diffuseRoughness=e.diffuseRoughness,this.diffuseRoughnessMap=e.diffuseRoughnessMap,this.dispersion=e.dispersion,this.ior=e.ior,this.iridescence=e.iridescence,this.iridescenceMap=e.iridescenceMap,this.iridescenceIOR=e.iridescenceIOR,this.iridescenceThicknessMinimum=e.iridescenceThicknessMinimum,this.iridescenceThicknessMaximum=e.iridescenceThicknessMaximum,this.iridescenceThicknessMap=e.iridescenceThicknessMap,this.retroreflectivity=e.retroreflectivity,this.sheen=e.sheen,this.sheenColor.copy(e.sheenColor),this.sheenColorMap=e.sheenColorMap,this.sheenRoughness=e.sheenRoughness,this.sheenRoughnessMap=e.sheenRoughnessMap,this.transmission=e.transmission,this.transmissionMap=e.transmissionMap,this.thickness=e.thickness,this.thicknessMap=e.thicknessMap,this.attenuationDistance=e.attenuationDistance,this.attenuationColor.copy(e.attenuationColor),this.specularIntensity=e.specularIntensity,this.specularIntensityMap=e.specularIntensityMap,this.specularColor.copy(e.specularColor),this.specularColorMap=e.specularColorMap,this}},$o=class extends qr{constructor(e){super(),this.isMeshLambertMaterial=!0,this.type=`MeshLambertMaterial`,this.color=new W(16777215),this.map=null,this.lightMap=null,this.lightMapIntensity=1,this.aoMap=null,this.aoMapIntensity=1,this.emissive=new W(0),this.emissiveIntensity=1,this.emissiveMap=null,this.bumpMap=null,this.bumpScale=1,this.normalMap=null,this.normalMapType=0,this.normalScale=new B(1,1),this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.specularMap=null,this.alphaMap=null,this.envMap=null,this.envMapRotation=new mn,this.combine=0,this.reflectivity=1,this.envMapIntensity=1,this.refractionRatio=.98,this.wireframe=!1,this.wireframeLinewidth=1,this.wireframeLinecap=`round`,this.wireframeLinejoin=`round`,this.flatShading=!1,this.fog=!0,this.setValues(e)}copy(e){return super.copy(e),this.color.copy(e.color),this.map=e.map,this.lightMap=e.lightMap,this.lightMapIntensity=e.lightMapIntensity,this.aoMap=e.aoMap,this.aoMapIntensity=e.aoMapIntensity,this.emissive.copy(e.emissive),this.emissiveMap=e.emissiveMap,this.emissiveIntensity=e.emissiveIntensity,this.bumpMap=e.bumpMap,this.bumpScale=e.bumpScale,this.normalMap=e.normalMap,this.normalMapType=e.normalMapType,this.normalScale.copy(e.normalScale),this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this.specularMap=e.specularMap,this.alphaMap=e.alphaMap,this.envMap=e.envMap,this.envMapRotation.copy(e.envMapRotation),this.combine=e.combine,this.reflectivity=e.reflectivity,this.envMapIntensity=e.envMapIntensity,this.refractionRatio=e.refractionRatio,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this.wireframeLinecap=e.wireframeLinecap,this.wireframeLinejoin=e.wireframeLinejoin,this.flatShading=e.flatShading,this.fog=e.fog,this}},es=class extends qr{constructor(e){super(),this.isMeshDepthMaterial=!0,this.type=`MeshDepthMaterial`,this.depthPacking=Be,this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.wireframe=!1,this.wireframeLinewidth=1,this.setValues(e)}copy(e){return super.copy(e),this.depthPacking=e.depthPacking,this.map=e.map,this.alphaMap=e.alphaMap,this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this.wireframe=e.wireframe,this.wireframeLinewidth=e.wireframeLinewidth,this}},ts=class extends qr{constructor(e){super(),this.isMeshDistanceMaterial=!0,this.type=`MeshDistanceMaterial`,this.map=null,this.alphaMap=null,this.displacementMap=null,this.displacementScale=1,this.displacementBias=0,this.setValues(e)}copy(e){return super.copy(e),this.map=e.map,this.alphaMap=e.alphaMap,this.displacementMap=e.displacementMap,this.displacementScale=e.displacementScale,this.displacementBias=e.displacementBias,this}};function ns(e,t){return!e||e.constructor===t?e:typeof t.BYTES_PER_ELEMENT==`number`?new t(e):Array.prototype.slice.call(e)}function rs(e){return e!==void 0&&e.inTangents!==void 0&&e.outTangents!==void 0}function is(e){function t(t,n){return e[t]-e[n]}let n=e.length,r=Array(n);for(let e=0;e!==n;++e)r[e]=e;return r.sort(t),r}function as(e,t,n){let r=e.length,i=new e.constructor(r);for(let a=0,o=0;o!==r;++a){let r=n[a]*t;for(let n=0;n!==t;++n)i[o++]=e[r+n]}return i}function os(e,t,n,r){let i=1,a=e[0];for(;a!==void 0&&a[r]===void 0;)a=e[i++];if(a===void 0)return;let o=a[r];if(o!==void 0){if(Array.isArray(o))do o=a[r],o!==void 0&&(t.push(a.time),n.push(...o)),a=e[i++];while(a!==void 0);else if(o.toArray!==void 0)do o=a[r],o!==void 0&&(t.push(a.time),o.toArray(n,n.length)),a=e[i++];while(a!==void 0);else do o=a[r],o!==void 0&&(t.push(a.time),n.push(o)),a=e[i++];while(a!==void 0)}}var ss=class{constructor(e,t,n,r){this.parameterPositions=e,this._cachedIndex=0,this.resultBuffer=r===void 0?new t.constructor(n):r,this.sampleValues=t,this.valueSize=n,this.settings=null,this.DefaultSettings_={}}evaluate(e){let t=this.parameterPositions,n=this._cachedIndex,r=t[n],i=t[n-1];validate_interval:{seek:{let a;linear_scan:{forward_scan:if(!(e<r)){for(let a=n+2;;){if(r===void 0){if(e<i)break forward_scan;return n=t.length,this._cachedIndex=n,this.copySampleValue_(n-1)}if(n===a)break;if(i=r,r=t[++n],e<r)break seek}a=t.length;break linear_scan}if(!(e>=i)){let o=t[1];e<o&&(n=2,i=o);for(let a=n-2;;){if(i===void 0)return this._cachedIndex=0,this.copySampleValue_(0);if(n===a)break;if(r=i,i=t[--n-1],e>=i)break seek}a=n,n=0;break linear_scan}break validate_interval}for(;n<a;){let r=n+a>>>1;e<t[r]?a=r:n=r+1}if(r=t[n],i=t[n-1],i===void 0)return this._cachedIndex=0,this.copySampleValue_(0);if(r===void 0)return n=t.length,this._cachedIndex=n,this.copySampleValue_(n-1)}this._cachedIndex=n,this.intervalChanged_(n,i,r)}return this.interpolate_(n,i,e,r)}getSettings_(){return this.settings||this.DefaultSettings_}copySampleValue_(e){let t=this.resultBuffer,n=this.sampleValues,r=this.valueSize,i=e*r;for(let e=0;e!==r;++e)t[e]=n[i+e];return t}interpolate_(){throw Error(`THREE.Interpolant: Call to abstract method.`)}intervalChanged_(){}},cs=class extends ss{constructor(e,t,n,r){super(e,t,n,r),this._weightPrev=-0,this._offsetPrev=-0,this._weightNext=-0,this._offsetNext=-0,this.DefaultSettings_={endingStart:Re,endingEnd:Re}}intervalChanged_(e,t,n){let r=this.parameterPositions,i=e-2,a=e+1,o=r[i],s=r[a];if(o===void 0)switch(this.getSettings_().endingStart){case F:i=e,o=2*t-n;break;case ze:i=r.length-2,o=t+r[i]-r[i+1];break;default:i=e,o=n}if(s===void 0)switch(this.getSettings_().endingEnd){case F:a=e,s=2*n-t;break;case ze:a=1,s=n+r[1]-r[0];break;default:a=e-1,s=t}let c=(n-t)*.5,l=this.valueSize;this._weightPrev=c/(t-o),this._weightNext=c/(s-n),this._offsetPrev=i*l,this._offsetNext=a*l}interpolate_(e,t,n,r){let i=this.resultBuffer,a=this.sampleValues,o=this.valueSize,s=e*o,c=s-o,l=this._offsetPrev,u=this._offsetNext,d=this._weightPrev,f=this._weightNext,p=(n-t)/(r-t),m=p*p,h=m*p,g=-d*h+2*d*m-d*p,_=(1+d)*h+(-1.5-2*d)*m+(-.5+d)*p+1,v=(-1-f)*h+(1.5+f)*m+.5*p,y=f*h-f*m;for(let e=0;e!==o;++e)i[e]=g*a[l+e]+_*a[c+e]+v*a[s+e]+y*a[u+e];return i}},ls=class extends ss{constructor(e,t,n,r){super(e,t,n,r)}interpolate_(e,t,n,r){let i=this.resultBuffer,a=this.sampleValues,o=this.valueSize,s=e*o,c=s-o,l=(n-t)/(r-t),u=1-l;for(let e=0;e!==o;++e)i[e]=a[c+e]*u+a[s+e]*l;return i}},us=class extends ss{constructor(e,t,n,r){super(e,t,n,r)}interpolate_(e){return this.copySampleValue_(e-1)}},ds=class extends ss{interpolate_(e,t,n,r){let i=this.resultBuffer,a=this.sampleValues,o=this.valueSize,s=e*o,c=s-o,l=this.inTangents,u=this.outTangents;if(!l||!u){let e=(n-t)/(r-t),l=1-e;for(let t=0;t!==o;++t)i[t]=a[c+t]*l+a[s+t]*e;return i}let d=o*2,f=e-1;for(let p=0;p!==o;++p){let o=a[c+p],m=a[s+p],h=f*d+p*2,g=u[h],_=u[h+1],v=e*d+p*2,y=l[v],b=l[v+1],x=ms(n,t,g,y,r);i[p]=fs(x,o,_,b,m)}return i}};function fs(e,t,n,r,i){let a=1-e;return a*a*a*t+3*a*a*e*n+3*a*e*e*r+e*e*e*i}function ps(e,t,n,r,i){let a=1-e;return 3*a*a*(n-t)+6*a*e*(r-n)+3*e*e*(i-r)}function ms(e,t,n,r,i){let a=(e-t)/(i-t);for(let o=0;o<8;o++){let o=fs(a,t,n,r,i)-e;if(Math.abs(o)<1e-10)break;let s=ps(a,t,n,r,i);if(Math.abs(s)<1e-10)break;a=Math.max(0,Math.min(1,a-o/s))}return a}var hs=class{constructor(e,t,n,r){if(e===void 0)throw Error(`THREE.KeyframeTrack: track name is undefined`);if(t===void 0||t.length===0)throw Error(`THREE.KeyframeTrack: no keyframes in track named `+e);this.name=e,this.times=ns(t,this.TimeBufferType),this.values=ns(n,this.ValueBufferType),this.setInterpolation(r||this.DefaultInterpolation)}static toJSON(e){let t=e.constructor,n;if(t.toJSON!==this.toJSON)n=t.toJSON(e);else{n={name:e.name,times:ns(e.times,Array),values:ns(e.values,Array)};let t=e.getInterpolation();t!==e.DefaultInterpolation&&(n.interpolation=t),rs(e.settings)&&(n.settings={inTangents:ns(e.settings.inTangents,Array),outTangents:ns(e.settings.outTangents,Array)})}return n.type=e.ValueTypeName,n}InterpolantFactoryMethodDiscrete(e){return new us(this.times,this.values,this.getValueSize(),e)}InterpolantFactoryMethodLinear(e){return new ls(this.times,this.values,this.getValueSize(),e)}InterpolantFactoryMethodSmooth(e){return new cs(this.times,this.values,this.getValueSize(),e)}InterpolantFactoryMethodBezier(e){let t=new ds(this.times,this.values,this.getValueSize(),e);return this.settings&&(t.inTangents=this.settings.inTangents,t.outTangents=this.settings.outTangents),t}setInterpolation(e){let t;switch(e){case Fe:t=this.InterpolantFactoryMethodDiscrete;break;case P:t=this.InterpolantFactoryMethodLinear;break;case Ie:t=this.InterpolantFactoryMethodSmooth;break;case Le:t=this.InterpolantFactoryMethodBezier}if(t===void 0){let t=`unsupported interpolation for `+this.ValueTypeName+` keyframe track named `+this.name;if(this.createInterpolant===void 0){if(e!==this.DefaultInterpolation)this.setInterpolation(this.DefaultInterpolation);else throw Error(t)}return L(`KeyframeTrack:`,t),this}return this.createInterpolant=t,this}getInterpolation(){switch(this.createInterpolant){case this.InterpolantFactoryMethodDiscrete:return Fe;case this.InterpolantFactoryMethodLinear:return P;case this.InterpolantFactoryMethodSmooth:return Ie;case this.InterpolantFactoryMethodBezier:return Le}}getValueSize(){return this.values.length/this.times.length}shift(e){if(e!==0){let t=this.times;for(let n=0,r=t.length;n!==r;++n)t[n]+=e;rs(this.settings)&&(gs(this.settings.inTangents,e),gs(this.settings.outTangents,e))}return this}scale(e){if(e!==1){let t=this.times;for(let n=0,r=t.length;n!==r;++n)t[n]*=e;rs(this.settings)&&(_s(this.settings.inTangents,e),_s(this.settings.outTangents,e))}return this}trim(e,t){let n=this.times,r=n.length,i=0,a=r-1;for(;i!==r&&n[i]<e;)++i;for(;a!==-1&&n[a]>t;)--a;if(++a,i!==0||a!==r){i>=a&&(a=Math.max(a,1),i=a-1);let e=this.getValueSize();this.times=n.slice(i,a),this.values=this.values.slice(i*e,a*e)}return this}validate(){let e=!0,t=this.getValueSize();t-Math.floor(t)!==0&&(R(`KeyframeTrack: Invalid value size in track.`,this),e=!1);let n=this.times,r=this.values,i=n.length;i===0&&(R(`KeyframeTrack: Track is empty.`,this),e=!1);let a=null;for(let t=0;t!==i;t++){let r=n[t];if(typeof r==`number`&&isNaN(r)){R(`KeyframeTrack: Time is not a valid number.`,this,t,r),e=!1;break}if(a!==null&&a>r){R(`KeyframeTrack: Out of order keys.`,this,t,r,a),e=!1;break}a=r}if(r!==void 0&&Ze(r))for(let t=0,n=r.length;t!==n;++t){let n=r[t];if(isNaN(n)){R(`KeyframeTrack: Value is not a valid number.`,this,t,n),e=!1;break}}return e}optimize(){let e=this.times.slice(),t=this.values.slice(),n=this.getValueSize(),r=this.getInterpolation()===Ie,i=e.length-1,a=1;for(let o=1;o<i;++o){let i=!1,s=e[o];if(s!==e[o+1]&&(o!==1||s!==e[0])){if(r)i=!0;else{let e=o*n,r=e-n,a=e+n;for(let o=0;o!==n;++o){let n=t[e+o];if(n!==t[r+o]||n!==t[a+o]){i=!0;break}}}}if(i){if(o!==a){e[a]=e[o];let r=o*n,i=a*n;for(let e=0;e!==n;++e)t[i+e]=t[r+e]}++a}}if(i>0){e[a]=e[i];for(let e=i*n,r=a*n,o=0;o!==n;++o)t[r+o]=t[e+o];++a}return a===e.length?(this.times=e,this.values=t):(this.times=e.slice(0,a),this.values=t.slice(0,a*n)),this}clone(){let e=this.times.slice(),t=this.values.slice(),n=this.constructor,r=new n(this.name,e,t);return r.createInterpolant=this.createInterpolant,rs(this.settings)&&(r.settings={inTangents:this.settings.inTangents.slice(),outTangents:this.settings.outTangents.slice()}),r}};function gs(e,t){for(let n=0,r=e.length;n!==r;n+=2)e[n]+=t}function _s(e,t){for(let n=0,r=e.length;n!==r;n+=2)e[n]*=t}hs.prototype.ValueTypeName=``,hs.prototype.TimeBufferType=Float32Array,hs.prototype.ValueBufferType=Float32Array,hs.prototype.DefaultInterpolation=P;var vs=class extends hs{constructor(e,t,n){super(e,t,n)}};vs.prototype.ValueTypeName=`bool`,vs.prototype.ValueBufferType=Array,vs.prototype.DefaultInterpolation=Fe,vs.prototype.InterpolantFactoryMethodLinear=void 0,vs.prototype.InterpolantFactoryMethodSmooth=void 0;var ys=class extends hs{constructor(e,t,n,r){super(e,t,n,r)}};ys.prototype.ValueTypeName=`color`;var bs=class extends hs{constructor(e,t,n,r){super(e,t,n,r)}};bs.prototype.ValueTypeName=`number`;var xs=class extends ss{constructor(e,t,n,r){super(e,t,n,r)}interpolate_(e,t,n,r){let i=this.resultBuffer,a=this.sampleValues,o=this.valueSize,s=(n-t)/(r-t),c=e*o;for(let e=c+o;c!==e;c+=4)Pt.slerpFlat(i,0,a,c-o,a,c,s);return i}},Ss=class extends hs{constructor(e,t,n,r){super(e,t,n,r)}InterpolantFactoryMethodLinear(e){return new xs(this.times,this.values,this.getValueSize(),e)}};Ss.prototype.ValueTypeName=`quaternion`,Ss.prototype.InterpolantFactoryMethodSmooth=void 0;var Cs=class extends hs{constructor(e,t,n){super(e,t,n)}};Cs.prototype.ValueTypeName=`string`,Cs.prototype.ValueBufferType=Array,Cs.prototype.DefaultInterpolation=Fe,Cs.prototype.InterpolantFactoryMethodLinear=void 0,Cs.prototype.InterpolantFactoryMethodSmooth=void 0;var ws=class extends hs{constructor(e,t,n,r){super(e,t,n,r)}};ws.prototype.ValueTypeName=`vector`;var Ts=class{constructor(e=``,t=-1,n=[],r=I){this.name=e,this.tracks=n,this.duration=t,this.blendMode=r,this.uuid=dt(),this.userData={},this.duration<0&&this.resetDuration()}static parse(e){let t=[],n=e.tracks,r=1/(e.fps||1);for(let e=0,i=n.length;e!==i;++e)t.push(Ds(n[e]).scale(r));let i=new this(e.name,e.duration,t,e.blendMode);return i.uuid=e.uuid,i.userData=JSON.parse(e.userData||`{}`),i}static toJSON(e){let t=[],n=e.tracks,r={name:e.name,duration:e.duration,tracks:t,uuid:e.uuid,blendMode:e.blendMode,userData:JSON.stringify(e.userData)};for(let e=0,r=n.length;e!==r;++e)t.push(hs.toJSON(n[e]));return r}static CreateFromMorphTargetSequence(e,t,n,r){let i=t.length,a=[];for(let e=0;e<i;e++){let o=[],s=[];o.push((e+i-1)%i,e,(e+1)%i),s.push(0,1,0);let c=is(o);o=as(o,1,c),s=as(s,1,c),!r&&o[0]===0&&(o.push(i),s.push(s[0])),a.push(new bs(`.morphTargetInfluences[`+t[e].name+`]`,o,s).scale(1/n))}return new this(e,-1,a)}static findByName(e,t){let n=e;if(!Array.isArray(e)){let t=e;n=t.geometry&&t.geometry.animations||t.animations}for(let e=0;e<n.length;e++)if(n[e].name===t)return n[e];return null}static CreateClipsFromMorphTargetSequences(e,t,n){let r={},i=/^([\w-]*?)([\d]+)$/;for(let t=0,n=e.length;t<n;t++){let n=e[t],a=n.name.match(i);if(a&&a.length>1){let e=a[1],t=r[e];t||(r[e]=t=[]),t.push(n)}}let a=[];for(let e in r)a.push(this.CreateFromMorphTargetSequence(e,r[e],t,n));return a}resetDuration(){let e=this.tracks,t=0;for(let n=0,r=e.length;n!==r;++n){let e=this.tracks[n];t=Math.max(t,e.times[e.times.length-1])}return this.duration=t,this}trim(){for(let e=0;e<this.tracks.length;e++)this.tracks[e].trim(0,this.duration);return this}validate(){let e=!0;for(let t=0;t<this.tracks.length;t++)e&&=this.tracks[t].validate();return e}optimize(){for(let e=0;e<this.tracks.length;e++)this.tracks[e].optimize();return this}clone(){let e=[];for(let t=0;t<this.tracks.length;t++)e.push(this.tracks[t].clone());let t=new this.constructor(this.name,this.duration,e,this.blendMode);return t.userData=JSON.parse(JSON.stringify(this.userData)),t}toJSON(){return this.constructor.toJSON(this)}};function Es(e){switch(e.toLowerCase()){case`scalar`:case`double`:case`float`:case`number`:case`integer`:return bs;case`vector`:case`vector2`:case`vector3`:case`vector4`:return ws;case`color`:return ys;case`quaternion`:return Ss;case`bool`:case`boolean`:return vs;case`string`:return Cs}throw Error(`THREE.KeyframeTrack: Unsupported typeName: `+e)}function Ds(e){if(e.type===void 0)throw Error(`THREE.KeyframeTrack: track type undefined, can not parse`);let t=Es(e.type);if(e.times===void 0){let t=[],n=[];os(e.keys,t,n,`value`),e.times=t,e.values=n}let n;return n=t.parse===void 0?new t(e.name,e.times,e.values,e.interpolation):t.parse(e),rs(e.settings)&&(n.settings={inTangents:ns(e.settings.inTangents,Float32Array),outTangents:ns(e.settings.outTangents,Float32Array)}),n}var Os={enabled:!1,files:{},add:function(e,t){this.enabled!==!1&&(ks(e)||(this.files[e]=t))},get:function(e){if(this.enabled!==!1&&!ks(e))return this.files[e]},remove:function(e){delete this.files[e]},clear:function(){this.files={}}};function ks(e){try{let t=e.slice(e.indexOf(`:`)+1);return new URL(t).protocol===`blob:`}catch{return!1}}var As=new class{constructor(e,t,n){let r=this,i=!1,a=0,o=0,s,c=[];this.onStart=void 0,this.onLoad=e,this.onProgress=t,this.onError=n,this._abortController=null,this.itemStart=function(e){o++,i===!1&&r.onStart!==void 0&&r.onStart(e,a,o),i=!0},this.itemEnd=function(e){a++,r.onProgress!==void 0&&r.onProgress(e,a,o),a===o&&(i=!1,r.onLoad!==void 0&&r.onLoad())},this.itemError=function(e){r.onError!==void 0&&r.onError(e)},this.resolveURL=function(e){return e=e.normalize(`NFC`),s?s(e):e},this.setURLModifier=function(e){return s=e,this},this.addHandler=function(e,t){return c.push(e,t),this},this.removeHandler=function(e){let t=c.indexOf(e);return t!==-1&&c.splice(t,2),this},this.getHandler=function(e){for(let t=0,n=c.length;t<n;t+=2){let n=c[t],r=c[t+1];if(n.global&&(n.lastIndex=0),n.test(e))return r}return null},this.abort=function(){return this.abortController.abort(),this._abortController=null,this}}get abortController(){return this._abortController||=new AbortController,this._abortController}},js=class{constructor(e){this.manager=e===void 0?As:e,this.crossOrigin=`anonymous`,this.withCredentials=!1,this.path=``,this.resourcePath=``,this.requestHeader={},this.priority=`auto`,this.cache=`default`,typeof __THREE_DEVTOOLS__<`u`&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent(`observe`,{detail:this}))}load(){}loadAsync(e,t){let n=this;return new Promise(function(r,i){n.load(e,r,t,i)})}parse(){}setCrossOrigin(e){return this.crossOrigin=e,this}setWithCredentials(e){return this.withCredentials=e,this}setPath(e){return this.path=e,this}setResourcePath(e){return this.resourcePath=e,this}setRequestHeader(e){return this.requestHeader=e,this}setPriority(e){return this.priority=e,this}setCache(e){return this.cache=e,this}abort(){return this}};js.DEFAULT_MATERIAL_NAME=`__DEFAULT`;var Ms={},Ns=class extends Error{constructor(e,t){super(e),this.response=t}},Ps=class extends js{constructor(e){super(e),this.mimeType=``,this.responseType=``,this._abortController=new AbortController}load(e,t,n,r){e===void 0&&(e=``),this.path!==void 0&&(e=this.path+e),e=this.manager.resolveURL(e);let i=Os.get(`file:${e}`);if(i!==void 0){this.manager.itemStart(e),setTimeout(()=>{t&&t(i),this.manager.itemEnd(e)},0);return}if(Ms[e]!==void 0){Ms[e].push({onLoad:t,onProgress:n,onError:r});return}Ms[e]=[],Ms[e].push({onLoad:t,onProgress:n,onError:r});let a=new Request(e,{headers:new Headers(this.requestHeader),credentials:this.withCredentials?`include`:`same-origin`,priority:this.priority,cache:this.cache,signal:typeof AbortSignal.any==`function`?AbortSignal.any([this._abortController.signal,this.manager.abortController.signal]):this._abortController.signal}),o=this.mimeType,s=this.responseType;fetch(a).then(t=>{if(t.status===200||t.status===0){if(t.status===0&&L(`FileLoader: HTTP Status 0 received.`),typeof ReadableStream>`u`||t.body===void 0||t.body.getReader===void 0)return t;let n=Ms[e],r=t.body.getReader(),i=t.headers.get(`X-File-Size`)||t.headers.get(`Content-Length`),a=i?parseInt(i):0,o=a!==0,s=0,c=new ReadableStream({start(e){t();function t(){r.read().then(({done:r,value:i})=>{if(r)e.close();else{s+=i.byteLength;let r=new ProgressEvent(`progress`,{lengthComputable:o,loaded:s,total:a});for(let e=0,t=n.length;e<t;e++){let t=n[e];t.onProgress&&t.onProgress(r)}e.enqueue(i),t()}},t=>{e.error(t)})}}});return new Response(c)}throw new Ns(`fetch for "${t.url}" responded with ${t.status}: ${t.statusText}`,t)}).then(e=>{switch(s){case`arraybuffer`:return e.arrayBuffer();case`blob`:return e.blob();case`document`:return e.text().then(e=>new DOMParser().parseFromString(e,o));case`json`:return e.json();default:if(o===``)return e.text();{let t=/charset="?([^;"\s]*)"?/i.exec(o),n=t&&t[1]?t[1].toLowerCase():void 0,r=new TextDecoder(n);return e.arrayBuffer().then(e=>r.decode(e))}}}).then(t=>{Os.add(`file:${e}`,t);let n=Ms[e];delete Ms[e];for(let e=0,r=n.length;e<r;e++){let r=n[e];r.onLoad&&r.onLoad(t)}}).catch(t=>{let n=Ms[e];if(n===void 0)throw this.manager.itemError(e),t;delete Ms[e];for(let e=0,r=n.length;e<r;e++){let r=n[e];r.onError&&r.onError(t)}this.manager.itemError(e)}).finally(()=>{this.manager.itemEnd(e)}),this.manager.itemStart(e)}setResponseType(e){return this.responseType=e,this}setMimeType(e){return this.mimeType=e,this}abort(){return this._abortController.abort(),this._abortController=new AbortController,this}},Fs=new WeakMap,Is=class extends js{constructor(e){super(e)}load(e,t,n,r){this.path!==void 0&&(e=this.path+e),e=this.manager.resolveURL(e);let i=this,a=Os.get(`image:${e}`);if(a!==void 0){if(a.complete===!0)i.manager.itemStart(e),setTimeout(function(){t&&t(a),i.manager.itemEnd(e)},0);else{let e=Fs.get(a);e===void 0&&(e=[],Fs.set(a,e)),e.push({onLoad:t,onError:r})}return a}let o=Qe(`img`);function s(){l(),t&&t(this);let n=Fs.get(this)||[];for(let e=0;e<n.length;e++){let t=n[e];t.onLoad&&t.onLoad(this)}Fs.delete(this),i.manager.itemEnd(e)}function c(t){l(),r&&r(t),Os.remove(`image:${e}`);let n=Fs.get(this)||[];for(let e=0;e<n.length;e++){let r=n[e];r.onError&&r.onError(t)}Fs.delete(this),i.manager.itemError(e),i.manager.itemEnd(e)}function l(){o.removeEventListener(`load`,s,!1),o.removeEventListener(`error`,c,!1)}return o.addEventListener(`load`,s,!1),o.addEventListener(`error`,c,!1),e.slice(0,5)!==`data:`&&this.crossOrigin!==void 0&&(o.crossOrigin=this.crossOrigin),Os.add(`image:${e}`,o),i.manager.itemStart(e),o.fetchPriority=this.priority,o.src=e,o}},Ls=class extends js{constructor(e){super(e)}load(e,t,n,r){let i=this,a=new wi,o=new Ps(this.manager);return o.setPriority(this.priority),o.setCache(this.cache),o.setResponseType(`arraybuffer`),o.setRequestHeader(this.requestHeader),o.setPath(this.path),o.setWithCredentials(i.withCredentials),o.load(e,function(e){let n;try{n=i.parse(e)}catch(e){r===void 0?R(e):r(e);return}i._applyTexData(a,n),t&&t(a,n)},n,r),a}createDataTexture(e){let t=new wi;return this._applyTexData(t,this.parse(e)),t}_applyTexData(e,t){t.image===void 0?t.data!==void 0&&(e.image.width=t.width,e.image.height=t.height,e.image.data=t.data):e.image=t.image,e.wrapS=t.wrapS===void 0?n:t.wrapS,e.wrapT=t.wrapT===void 0?n:t.wrapT,e.magFilter=t.magFilter===void 0?s:t.magFilter,e.minFilter=t.minFilter===void 0?s:t.minFilter,e.anisotropy=t.anisotropy===void 0?1:t.anisotropy,t.colorSpace!==void 0&&(e.colorSpace=t.colorSpace),t.flipY!==void 0&&(e.flipY=t.flipY),t.format!==void 0&&(e.format=t.format),t.type!==void 0&&(e.type=t.type),t.mipmaps!==void 0&&(e.mipmaps=t.mipmaps,e.minFilter=l),t.mipmapCount===1&&(e.minFilter=s),t.generateMipmaps!==void 0&&(e.generateMipmaps=t.generateMipmaps),e.needsUpdate=!0}},Rs=class extends js{constructor(e){super(e)}load(e,t,n,r){let i=new Qt,a=new Is(this.manager);return a.setPriority(this.priority),a.setCache(this.cache),a.setCrossOrigin(this.crossOrigin),a.setPath(this.path),a.load(e,function(e){i.image=e,i.needsUpdate=!0,t!==void 0&&t(i)},n,r),i}},zs=class extends jn{static registerNode(e){this.prototype._lightNode=e}constructor(e,t=1){super(),this.isLight=!0,this.type=`Light`,this.color=new W(e),this.intensity=t}copy(e,t){return super.copy(e,t),this.color.copy(e.color),this.intensity=e.intensity,this}toJSON(e){let t=super.toJSON(e);return t.object.color=this.color.getHex(),t.object.intensity=this.intensity,t}},Bs=class extends zs{constructor(e,t,n){super(e,n),this.isHemisphereLight=!0,this.type=`HemisphereLight`,this.position.copy(jn.DEFAULT_UP),this.updateMatrix(),this.groundColor=new W(t)}copy(e,t){return super.copy(e,t),this.groundColor.copy(e.groundColor),this}toJSON(e){let t=super.toJSON(e);return t.object.groundColor=this.groundColor.getHex(),t}},Vs=new H,Hs=new V,Us=new V,Ws=class{constructor(e){this.camera=e,this.intensity=1,this.bias=0,this.biasNode=null,this.normalBias=0,this.radius=1,this.blurSamples=8,this.mapSize=new B(512,512),this.mapType=u,this.map=null,this.mapPass=null,this.matrix=new H,this.autoUpdate=!0,this.needsUpdate=!1,this._frustum=new Bi,this._frameExtents=new B(1,1),this._viewportCount=1,this._viewports=[new $t(0,0,1,1)]}getViewportCount(){return this._viewportCount}getCamera(){return this.camera}getFrustum(){return this._frustum}updateMatrices(e){let t=this.camera;Hs.setFromMatrixPosition(e.matrixWorld),t.position.copy(Hs),Us.setFromMatrixPosition(e.target.matrixWorld),t.lookAt(Us),t.updateMatrixWorld(),this._updateMatrix(t,this.matrix,this._frustum)}_updateMatrix(e,t,n,r){Vs.multiplyMatrices(e.projectionMatrix,e.matrixWorldInverse),n.setFromProjectionMatrix(Vs,e.coordinateSystem,e.reversedDepth);let i=this._frameExtents,a=r?r.z/i.x:1,o=r?r.w/i.y:1,s=r?r.x/i.x:0,c=r?r.y/i.y:0;e.coordinateSystem===2001||e.reversedDepth?t.set(.5*a,0,0,.5*a+s,0,.5*o,0,.5*o+c,0,0,1,0,0,0,0,1):t.set(.5*a,0,0,.5*a+s,0,.5*o,0,.5*o+c,0,0,.5,.5,0,0,0,1),t.multiply(Vs)}getViewport(e){return this._viewports[e]}getFrameExtents(){return this._frameExtents}dispose(){this.map&&this.map.dispose(),this.mapPass&&this.mapPass.dispose()}copy(e){return this.camera=e.camera.clone(),this.intensity=e.intensity,this.bias=e.bias,this.radius=e.radius,this.autoUpdate=e.autoUpdate,this.needsUpdate=e.needsUpdate,this.normalBias=e.normalBias,this.blurSamples=e.blurSamples,this.mapSize.copy(e.mapSize),this.mapType=e.mapType,this.biasNode=e.biasNode,this}clone(){return new this.constructor().copy(this)}toJSON(){let e={};return e.intensity=this.intensity,e.bias=this.bias,e.normalBias=this.normalBias,e.radius=this.radius,e.blurSamples=this.blurSamples,e.mapSize=this.mapSize.toArray(),e.mapType=this.mapType,e.camera=this.camera.toJSON(!1).object,delete e.camera.matrix,e}},Gs=new V,Ks=new Pt,qs=new V,Js=class extends jn{constructor(){super(),this.isCamera=!0,this.type=`Camera`,this.matrixWorldInverse=new H,this.projectionMatrix=new H,this.projectionMatrixInverse=new H,this.coordinateSystem=Ye,this._reversedDepth=!1}get reversedDepth(){return this._reversedDepth}copy(e,t){return super.copy(e,t),this.matrixWorldInverse.copy(e.matrixWorldInverse),this.projectionMatrix.copy(e.projectionMatrix),this.projectionMatrixInverse.copy(e.projectionMatrixInverse),this.coordinateSystem=e.coordinateSystem,this}getWorldDirection(e){return super.getWorldDirection(e).negate()}updateMatrixWorld(e){super.updateMatrixWorld(e),this.matrixWorld.decompose(Gs,Ks,qs),qs.x===1&&qs.y===1&&qs.z===1?this.matrixWorldInverse.copy(this.matrixWorld).invert():this.matrixWorldInverse.compose(Gs,Ks,qs.set(1,1,1)).invert()}updateWorldMatrix(e,t,n=!1){super.updateWorldMatrix(e,t,n),this.matrixWorld.decompose(Gs,Ks,qs),qs.x===1&&qs.y===1&&qs.z===1?this.matrixWorldInverse.copy(this.matrixWorld).invert():this.matrixWorldInverse.compose(Gs,Ks,qs.set(1,1,1)).invert()}clone(){return new this.constructor().copy(this)}},Ys=new V,Xs=new B,Zs=new B,Qs=class extends Js{constructor(e=50,t=1,n=.1,r=2e3){super(),this.isPerspectiveCamera=!0,this.type=`PerspectiveCamera`,this.fov=e,this.zoom=1,this.near=n,this.far=r,this.focus=10,this.aspect=t,this.view=null,this.filmGauge=35,this.filmOffset=0,this.updateProjectionMatrix()}copy(e,t){return super.copy(e,t),this.fov=e.fov,this.zoom=e.zoom,this.near=e.near,this.far=e.far,this.focus=e.focus,this.aspect=e.aspect,this.view=e.view===null?null:Object.assign({},e.view),this.filmGauge=e.filmGauge,this.filmOffset=e.filmOffset,this}setFocalLength(e){let t=.5*this.getFilmHeight()/e;this.fov=ut*2*Math.atan(t),this.updateProjectionMatrix()}getFocalLength(){let e=Math.tan(lt*.5*this.fov);return .5*this.getFilmHeight()/e}getEffectiveFOV(){return ut*2*Math.atan(Math.tan(lt*.5*this.fov)/this.zoom)}getFilmWidth(){return this.filmGauge*Math.min(this.aspect,1)}getFilmHeight(){return this.filmGauge/Math.max(this.aspect,1)}getViewBounds(e,t,n){Ys.set(-1,-1,.5).applyMatrix4(this.projectionMatrixInverse),t.set(Ys.x,Ys.y).multiplyScalar(-e/Ys.z),Ys.set(1,1,.5).applyMatrix4(this.projectionMatrixInverse),n.set(Ys.x,Ys.y).multiplyScalar(-e/Ys.z)}getViewSize(e,t){return this.getViewBounds(e,Xs,Zs),t.subVectors(Zs,Xs)}setViewOffset(e,t,n,r,i,a){this.aspect=e/t,this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=e,this.view.fullHeight=t,this.view.offsetX=n,this.view.offsetY=r,this.view.width=i,this.view.height=a,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){let e=this.near,t=e*Math.tan(lt*.5*this.fov)/this.zoom,n=2*t,r=this.aspect*n,i=-.5*r,a=this.view;if(this.view!==null&&this.view.enabled){let e=a.fullWidth,o=a.fullHeight;i+=a.offsetX*r/e,t-=a.offsetY*n/o,r*=a.width/e,n*=a.height/o}let o=this.filmOffset;o!==0&&(i+=e*o/this.getFilmWidth()),this.projectionMatrix.makePerspective(i,i+r,t,t-n,e,this.far,this.coordinateSystem,this.reversedDepth),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(e){let t=super.toJSON(e);return t.object.fov=this.fov,t.object.zoom=this.zoom,t.object.near=this.near,t.object.far=this.far,t.object.focus=this.focus,t.object.aspect=this.aspect,this.view!==null&&(t.object.view=Object.assign({},this.view)),t.object.filmGauge=this.filmGauge,t.object.filmOffset=this.filmOffset,t}},$s=class extends Ws{constructor(){super(new Qs(50,1,.5,500)),this.isSpotLightShadow=!0,this.focus=1,this.aspect=1}updateMatrices(e){let t=this.camera,n=ut*2*e.angle*this.focus,r=this.mapSize.width/this.mapSize.height*this.aspect,i=e.distance||t.far;(n!==t.fov||r!==t.aspect||i!==t.far)&&(t.fov=n,t.aspect=r,t.far=i,t.updateProjectionMatrix()),super.updateMatrices(e)}copy(e){return super.copy(e),this.focus=e.focus,this.aspect=e.aspect,this}toJSON(){let e=super.toJSON();return e.focus=this.focus,e.aspect=this.aspect,e}},ec=class extends zs{constructor(e,t,n=0,r=Math.PI/3,i=0,a=2){super(e,t),this.isSpotLight=!0,this.type=`SpotLight`,this.position.copy(jn.DEFAULT_UP),this.updateMatrix(),this.target=new jn,this.distance=n,this.angle=r,this.penumbra=i,this.decay=a,this.map=null,this.shadow=new $s}get power(){return this.intensity*Math.PI}set power(e){this.intensity=e/Math.PI}dispose(){super.dispose(),this.shadow.dispose()}copy(e,t){return super.copy(e,t),this.distance=e.distance,this.angle=e.angle,this.penumbra=e.penumbra,this.decay=e.decay,this.target=e.target.clone(),this.map=e.map,this.shadow=e.shadow.clone(),this}toJSON(e){let t=super.toJSON(e);return t.object.distance=this.distance,t.object.angle=this.angle,t.object.decay=this.decay,t.object.penumbra=this.penumbra,t.object.target=this.target.uuid,this.map&&this.map.isTexture&&(t.object.map=this.map.toJSON(e).uuid),t.object.shadow=this.shadow.toJSON(),t}},tc=class extends Ws{constructor(){super(new Qs(90,1,.5,500)),this.isPointLightShadow=!0}},nc=class extends zs{constructor(e,t,n=0,r=2){super(e,t),this.isPointLight=!0,this.type=`PointLight`,this.distance=n,this.decay=r,this.shadow=new tc}get power(){return this.intensity*4*Math.PI}set power(e){this.intensity=e/(4*Math.PI)}dispose(){super.dispose(),this.shadow.dispose()}copy(e,t){return super.copy(e,t),this.distance=e.distance,this.decay=e.decay,this.shadow=e.shadow.clone(),this}toJSON(e){let t=super.toJSON(e);return t.object.distance=this.distance,t.object.decay=this.decay,t.object.shadow=this.shadow.toJSON(),t}},rc=class extends Js{constructor(e=-1,t=1,n=1,r=-1,i=.1,a=2e3){super(),this.isOrthographicCamera=!0,this.type=`OrthographicCamera`,this.zoom=1,this.view=null,this.left=e,this.right=t,this.top=n,this.bottom=r,this.near=i,this.far=a,this.updateProjectionMatrix()}copy(e,t){return super.copy(e,t),this.left=e.left,this.right=e.right,this.top=e.top,this.bottom=e.bottom,this.near=e.near,this.far=e.far,this.zoom=e.zoom,this.view=e.view===null?null:Object.assign({},e.view),this}setViewOffset(e,t,n,r,i,a){this.view===null&&(this.view={enabled:!0,fullWidth:1,fullHeight:1,offsetX:0,offsetY:0,width:1,height:1}),this.view.enabled=!0,this.view.fullWidth=e,this.view.fullHeight=t,this.view.offsetX=n,this.view.offsetY=r,this.view.width=i,this.view.height=a,this.updateProjectionMatrix()}clearViewOffset(){this.view!==null&&(this.view.enabled=!1),this.updateProjectionMatrix()}updateProjectionMatrix(){let e=(this.right-this.left)/(2*this.zoom),t=(this.top-this.bottom)/(2*this.zoom),n=(this.right+this.left)/2,r=(this.top+this.bottom)/2,i=n-e,a=n+e,o=r+t,s=r-t;if(this.view!==null&&this.view.enabled){let e=(this.right-this.left)/this.view.fullWidth/this.zoom,t=(this.top-this.bottom)/this.view.fullHeight/this.zoom;i+=e*this.view.offsetX,a=i+e*this.view.width,o-=t*this.view.offsetY,s=o-t*this.view.height}this.projectionMatrix.makeOrthographic(i,a,o,s,this.near,this.far,this.coordinateSystem,this.reversedDepth),this.projectionMatrixInverse.copy(this.projectionMatrix).invert()}toJSON(e){let t=super.toJSON(e);return t.object.zoom=this.zoom,t.object.left=this.left,t.object.right=this.right,t.object.top=this.top,t.object.bottom=this.bottom,t.object.near=this.near,t.object.far=this.far,this.view!==null&&(t.object.view=Object.assign({},this.view)),t}},ic=class extends Ws{constructor(){super(new rc(-5,5,5,-5,.5,500)),this.isDirectionalLightShadow=!0}},ac=class extends zs{constructor(e,t){super(e,t),this.isDirectionalLight=!0,this.type=`DirectionalLight`,this.position.copy(jn.DEFAULT_UP),this.updateMatrix(),this.target=new jn,this.shadow=new ic}dispose(){super.dispose(),this.shadow.dispose()}copy(e){return super.copy(e),this.target=e.target.clone(),this.shadow=e.shadow.clone(),this}toJSON(e){let t=super.toJSON(e);return t.object.shadow=this.shadow.toJSON(),t.object.target=this.target.uuid,t}},oc=class extends zs{constructor(e,t){super(e,t),this.isAmbientLight=!0,this.type=`AmbientLight`}},sc=class{static extractUrlBase(e){let t=e.lastIndexOf(`/`);return t===-1?`./`:e.slice(0,t+1)}static resolveURL(e,t){return typeof e!=`string`||e===``?``:(/^https?:\/\//i.test(t)&&/^\//.test(e)&&(t=t.replace(/(^https?:\/\/[^\/]+).*/i,`$1`)),/^(https?:)?\/\//i.test(e)||/^data:.*,.*$/i.test(e)||/^blob:.*$/i.test(e)?e:t+e)}},cc=new WeakMap,lc=class extends js{constructor(e){super(e),this.isImageBitmapLoader=!0,typeof createImageBitmap>`u`&&L(`ImageBitmapLoader: createImageBitmap() not supported.`),typeof fetch>`u`&&L(`ImageBitmapLoader: fetch() not supported.`),this.options={premultiplyAlpha:`none`},this._abortController=new AbortController}setOptions(e){return this.options=e,this}load(e,t,n,r){e===void 0&&(e=``),this.path!==void 0&&(e=this.path+e),e=this.manager.resolveURL(e);let i=this,a=Os.get(`image-bitmap:${e}`);if(a!==void 0){if(i.manager.itemStart(e),a.then){a.then(n=>{cc.has(a)===!0?(r&&r(cc.get(a)),i.manager.itemError(e),i.manager.itemEnd(e)):(t&&t(n),i.manager.itemEnd(e))});return}setTimeout(function(){t&&t(a),i.manager.itemEnd(e)},0);return}let o={};o.credentials=this.withCredentials||this.crossOrigin!==`anonymous`?`include`:`same-origin`,o.headers=this.requestHeader,o.priority=this.priority,o.cache=this.cache,o.signal=typeof AbortSignal.any==`function`?AbortSignal.any([this._abortController.signal,this.manager.abortController.signal]):this._abortController.signal;let s=fetch(e,o).then(function(e){return e.blob()}).then(function(e){return createImageBitmap(e,Object.assign({},i.options,{colorSpaceConversion:`none`}))}).then(function(n){return Os.add(`image-bitmap:${e}`,n),t&&t(n),i.manager.itemEnd(e),n}).catch(function(t){r&&r(t),cc.set(s,t),Os.remove(`image-bitmap:${e}`),i.manager.itemError(e),i.manager.itemEnd(e)});Os.add(`image-bitmap:${e}`,s),i.manager.itemStart(e)}abort(){return this._abortController.abort(),this._abortController=new AbortController,this}},uc=-90,dc=1,fc=class extends jn{constructor(e,t,n){super(),this.type=`CubeCamera`,this.renderTarget=n,this.coordinateSystem=null,this.activeMipmapLevel=0;let r=new Qs(uc,dc,e,t);r.layers=this.layers,this.add(r);let i=new Qs(uc,dc,e,t);i.layers=this.layers,this.add(i);let a=new Qs(uc,dc,e,t);a.layers=this.layers,this.add(a);let o=new Qs(uc,dc,e,t);o.layers=this.layers,this.add(o);let s=new Qs(uc,dc,e,t);s.layers=this.layers,this.add(s);let c=new Qs(uc,dc,e,t);c.layers=this.layers,this.add(c)}updateCoordinateSystem(){let e=this.coordinateSystem,t=this.children.concat(),[n,r,i,a,o,s]=t;for(let e of t)this.remove(e);if(e===2e3)n.up.set(0,1,0),n.lookAt(1,0,0),r.up.set(0,1,0),r.lookAt(-1,0,0),i.up.set(0,0,-1),i.lookAt(0,1,0),a.up.set(0,0,1),a.lookAt(0,-1,0),o.up.set(0,1,0),o.lookAt(0,0,1),s.up.set(0,1,0),s.lookAt(0,0,-1);else if(e===2001)n.up.set(0,-1,0),n.lookAt(-1,0,0),r.up.set(0,-1,0),r.lookAt(1,0,0),i.up.set(0,0,1),i.lookAt(0,1,0),a.up.set(0,0,-1),a.lookAt(0,-1,0),o.up.set(0,-1,0),o.lookAt(0,0,1),s.up.set(0,-1,0),s.lookAt(0,0,-1);else throw Error(`THREE.CubeCamera.updateCoordinateSystem(): Invalid coordinate system: `+e);for(let e of t)this.add(e),e.updateMatrixWorld()}update(e,t){this.parent===null&&this.updateMatrixWorld();let{renderTarget:n,activeMipmapLevel:r}=this;this.coordinateSystem!==e.coordinateSystem&&(this.coordinateSystem=e.coordinateSystem,this.updateCoordinateSystem());let[i,a,o,s,c,l]=this.children,u=e.getRenderTarget(),d=e.getActiveCubeFace(),f=e.getActiveMipmapLevel(),p=e.xr.enabled;e.xr.enabled=!1;let m=n.texture.mipmapsAutoUpdate;n.texture.mipmapsAutoUpdate=!1;let h=!1;h=e.isWebGLRenderer===!0?e.state.buffers.depth.getReversed():e.reversedDepthBuffer,e.setRenderTarget(n,0,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,i),e.setRenderTarget(n,1,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,a),e.setRenderTarget(n,2,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,o),e.setRenderTarget(n,3,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,s),e.setRenderTarget(n,4,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,c),n.texture.mipmapsAutoUpdate=m,e.setRenderTarget(n,5,r),h&&e.autoClear===!1&&e.clearDepth(),e.render(t,l),e.setRenderTarget(u,d,f),e.xr.enabled=p,n.texture.needsPMREMUpdate=!0}},pc=class extends Qs{constructor(e=[]){super(),this.isArrayCamera=!0,this.isMultiViewCamera=!1,this.cameras=e,this.perCameraFrustumCulled=!1}},mc=`\\[\\]\\.:\\/`,hc=RegExp(`[\\[\\]\\.:\\/]`,`g`),gc=`[^\\[\\]\\.:\\/]`,_c=`[^`+mc.replace(`\\.`,``)+`]`,vc=`((?:WC+[\\/:])*)`.replace(`WC`,gc),yc=`(WCOD+)?`.replace(`WCOD`,_c),bc=`(?:\\.(WC+)(?:\\[(.+)\\])?)?`.replace(`WC`,gc),xc=`\\.(WC+)(?:\\[(.+)\\])?`.replace(`WC`,gc),Sc=RegExp(`^`+vc+yc+bc+xc+`$`),Cc=[`material`,`materials`,`bones`,`map`],wc=class{constructor(e,t,n){let r=n||Tc.parseTrackName(t);this._targetGroup=e,this._bindings=e.subscribe_(t,r)}getValue(e,t){this.bind();let n=this._targetGroup.nCachedObjects_,r=this._bindings[n];r!==void 0&&r.getValue(e,t)}setValue(e,t){let n=this._bindings;for(let r=this._targetGroup.nCachedObjects_,i=n.length;r!==i;++r)n[r].setValue(e,t)}bind(){let e=this._bindings;for(let t=this._targetGroup.nCachedObjects_,n=e.length;t!==n;++t)e[t].bind()}unbind(){let e=this._bindings;for(let t=this._targetGroup.nCachedObjects_,n=e.length;t!==n;++t)e[t].unbind()}},Tc=class e{constructor(t,n,r){this.path=n,this.parsedPath=r||e.parseTrackName(n),this.node=e.findNode(t,this.parsedPath.nodeName),this.rootNode=t,this.getValue=this._getValue_unbound,this.setValue=this._setValue_unbound}static create(t,n,r){return t&&t.isAnimationObjectGroup?new e.Composite(t,n,r):new e(t,n,r)}static sanitizeNodeName(e){return e.replace(/\s/g,`_`).replace(hc,``)}static parseTrackName(e){let t=Sc.exec(e);if(t===null)throw Error(`THREE.PropertyBinding: Cannot parse trackName: `+e);let n={nodeName:t[2],objectName:t[3],objectIndex:t[4],propertyName:t[5],propertyIndex:t[6]},r=n.nodeName&&n.nodeName.lastIndexOf(`.`);if(r!==void 0&&r!==-1){let e=n.nodeName.substring(r+1);Cc.indexOf(e)!==-1&&(n.nodeName=n.nodeName.substring(0,r),n.objectName=e)}if(n.propertyName===null||n.propertyName.length===0)throw Error(`THREE.PropertyBinding: can not parse propertyName from trackName: `+e);return n}static findNode(e,t){if(t===void 0||t===``||t===`.`||t===-1||t===e.name||t===e.uuid)return e;if(e.skeleton){let n=e.skeleton.getBoneByName(t);if(n!==void 0)return n}if(e.children){let n=function(e){for(let r=0;r<e.length;r++){let i=e[r];if(i.name===t||i.uuid===t)return i;let a=n(i.children);if(a)return a}return null},r=n(e.children);if(r)return r}return null}_getValue_unavailable(){}_setValue_unavailable(){}_getValue_direct(e,t){e[t]=this.targetObject[this.propertyName]}_getValue_array(e,t){let n=this.resolvedProperty;for(let r=0,i=n.length;r!==i;++r)e[t++]=n[r]}_getValue_arrayElement(e,t){e[t]=this.resolvedProperty[this.propertyIndex]}_getValue_toArray(e,t){this.resolvedProperty.toArray(e,t)}_setValue_direct(e,t){this.targetObject[this.propertyName]=e[t]}_setValue_direct_setNeedsUpdate(e,t){this.targetObject[this.propertyName]=e[t],this.targetObject.needsUpdate=!0}_setValue_direct_setMatrixWorldNeedsUpdate(e,t){this.targetObject[this.propertyName]=e[t],this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_array(e,t){let n=this.resolvedProperty;for(let r=0,i=n.length;r!==i;++r)n[r]=e[t++]}_setValue_array_setNeedsUpdate(e,t){let n=this.resolvedProperty;for(let r=0,i=n.length;r!==i;++r)n[r]=e[t++];this.targetObject.needsUpdate=!0}_setValue_array_setMatrixWorldNeedsUpdate(e,t){let n=this.resolvedProperty;for(let r=0,i=n.length;r!==i;++r)n[r]=e[t++];this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_arrayElement(e,t){this.resolvedProperty[this.propertyIndex]=e[t]}_setValue_arrayElement_setNeedsUpdate(e,t){this.resolvedProperty[this.propertyIndex]=e[t],this.targetObject.needsUpdate=!0}_setValue_arrayElement_setMatrixWorldNeedsUpdate(e,t){this.resolvedProperty[this.propertyIndex]=e[t],this.targetObject.matrixWorldNeedsUpdate=!0}_setValue_fromArray(e,t){this.resolvedProperty.fromArray(e,t)}_setValue_fromArray_setNeedsUpdate(e,t){this.resolvedProperty.fromArray(e,t),this.targetObject.needsUpdate=!0}_setValue_fromArray_setMatrixWorldNeedsUpdate(e,t){this.resolvedProperty.fromArray(e,t),this.targetObject.matrixWorldNeedsUpdate=!0}_getValue_unbound(e,t){this.bind(),this.getValue(e,t)}_setValue_unbound(e,t){this.bind(),this.setValue(e,t)}bind(){let t=this.node,n=this.parsedPath,r=n.objectName,i=n.propertyName,a=n.propertyIndex;if(t||(t=e.findNode(this.rootNode,n.nodeName),this.node=t),this.getValue=this._getValue_unavailable,this.setValue=this._setValue_unavailable,!t){L(`PropertyBinding: No target node found for track: `+this.path+`.`);return}if(r){let e=n.objectIndex;switch(r){case`materials`:if(!t.material){R(`PropertyBinding: Can not bind to material as node does not have a material.`,this);return}if(!t.material.materials){R(`PropertyBinding: Can not bind to material.materials as node.material does not have a materials array.`,this);return}t=t.material.materials;break;case`bones`:if(!t.skeleton){R(`PropertyBinding: Can not bind to bones as node does not have a skeleton.`,this);return}t=t.skeleton.bones;for(let n=0;n<t.length;n++)if(t[n].name===e){e=n;break}break;case`map`:if(`map`in t){t=t.map;break}if(!t.material){R(`PropertyBinding: Can not bind to material as node does not have a material.`,this);return}if(!t.material.map){R(`PropertyBinding: Can not bind to material.map as node.material does not have a map.`,this);return}t=t.material.map;break;default:if(t[r]===void 0){R(`PropertyBinding: Can not bind to objectName of node undefined.`,this);return}t=t[r]}if(e!==void 0){if(t[e]===void 0){R(`PropertyBinding: Trying to bind to objectIndex of objectName, but is undefined.`,this,t);return}t=t[e]}}let o=t[i];if(o===void 0){let e=n.nodeName;R(`PropertyBinding: Trying to update property for track: `+e+`.`+i+` but it wasn't found.`,t);return}let s=this.Versioning.None;this.targetObject=t,t.isMaterial===!0?s=this.Versioning.NeedsUpdate:t.isObject3D===!0&&(s=this.Versioning.MatrixWorldNeedsUpdate);let c=this.BindingType.Direct;if(a!==void 0){if(i===`morphTargetInfluences`){if(!t.geometry){R(`PropertyBinding: Can not bind to morphTargetInfluences because node does not have a geometry.`,this);return}if(!t.geometry.morphAttributes){R(`PropertyBinding: Can not bind to morphTargetInfluences because node does not have a geometry.morphAttributes.`,this);return}t.morphTargetDictionary[a]!==void 0&&(a=t.morphTargetDictionary[a])}c=this.BindingType.ArrayElement,this.resolvedProperty=o,this.propertyIndex=a}else o.fromArray!==void 0&&o.toArray!==void 0?(c=this.BindingType.HasFromToArray,this.resolvedProperty=o):Array.isArray(o)?(c=this.BindingType.EntireArray,this.resolvedProperty=o):this.propertyName=i;this.getValue=this.GetterByBindingType[c],this.setValue=this.SetterByBindingTypeAndVersioning[c][s]}unbind(){this.node=null,this.getValue=this._getValue_unbound,this.setValue=this._setValue_unbound}};Tc.Composite=wc,Tc.prototype.BindingType={Direct:0,EntireArray:1,ArrayElement:2,HasFromToArray:3},Tc.prototype.Versioning={None:0,NeedsUpdate:1,MatrixWorldNeedsUpdate:2},Tc.prototype.GetterByBindingType=[Tc.prototype._getValue_direct,Tc.prototype._getValue_array,Tc.prototype._getValue_arrayElement,Tc.prototype._getValue_toArray],Tc.prototype.SetterByBindingTypeAndVersioning=[[Tc.prototype._setValue_direct,Tc.prototype._setValue_direct_setNeedsUpdate,Tc.prototype._setValue_direct_setMatrixWorldNeedsUpdate],[Tc.prototype._setValue_array,Tc.prototype._setValue_array_setNeedsUpdate,Tc.prototype._setValue_array_setMatrixWorldNeedsUpdate],[Tc.prototype._setValue_arrayElement,Tc.prototype._setValue_arrayElement_setNeedsUpdate,Tc.prototype._setValue_arrayElement_setMatrixWorldNeedsUpdate],[Tc.prototype._setValue_fromArray,Tc.prototype._setValue_fromArray_setNeedsUpdate,Tc.prototype._setValue_fromArray_setMatrixWorldNeedsUpdate]],class{static{this.prototype.isMatrix2=!0}constructor(e,t,n,r){this.elements=[1,0,0,1],e!==void 0&&this.set(e,t,n,r)}identity(){return this.set(1,0,0,1),this}fromArray(e,t=0){for(let n=0;n<4;n++)this.elements[n]=e[n+t];return this}set(e,t,n,r){let i=this.elements;return i[0]=e,i[2]=t,i[1]=n,i[3]=r,this}};function Ec(e,t,n,r){let i=Dc(r);switch(n){case C:return e*t;case O:return e*t/i.components*i.byteLength;case k:return e*t/i.components*i.byteLength;case A:return e*t*2/i.components*i.byteLength;case ee:return e*t*2/i.components*i.byteLength;case w:return e*t*3/i.components*i.byteLength;case T:return e*t*4/i.components*i.byteLength;case te:return e*t*4/i.components*i.byteLength;case ne:case j:return Math.floor((e+3)/4)*Math.floor((t+3)/4)*8;case re:case M:return Math.floor((e+3)/4)*Math.floor((t+3)/4)*16;case ae:case se:return Math.max(e,16)*Math.max(t,8)/4;case ie:case oe:return Math.max(e,8)*Math.max(t,8)/2;case ce:case le:case N:case de:return Math.floor((e+3)/4)*Math.floor((t+3)/4)*8;case ue:case fe:case pe:return Math.floor((e+3)/4)*Math.floor((t+3)/4)*16;case me:return Math.floor((e+3)/4)*Math.floor((t+3)/4)*16;case he:return Math.floor((e+4)/5)*Math.floor((t+3)/4)*16;case ge:return Math.floor((e+4)/5)*Math.floor((t+4)/5)*16;case _e:return Math.floor((e+5)/6)*Math.floor((t+4)/5)*16;case ve:return Math.floor((e+5)/6)*Math.floor((t+5)/6)*16;case ye:return Math.floor((e+7)/8)*Math.floor((t+4)/5)*16;case be:return Math.floor((e+7)/8)*Math.floor((t+5)/6)*16;case xe:return Math.floor((e+7)/8)*Math.floor((t+7)/8)*16;case Se:return Math.floor((e+9)/10)*Math.floor((t+4)/5)*16;case Ce:return Math.floor((e+9)/10)*Math.floor((t+5)/6)*16;case we:return Math.floor((e+9)/10)*Math.floor((t+7)/8)*16;case Te:return Math.floor((e+9)/10)*Math.floor((t+9)/10)*16;case Ee:return Math.floor((e+11)/12)*Math.floor((t+9)/10)*16;case De:return Math.floor((e+11)/12)*Math.floor((t+11)/12)*16;case Oe:case ke:case Ae:return Math.ceil(e/4)*Math.ceil(t/4)*16;case je:case Me:return Math.ceil(e/4)*Math.ceil(t/4)*8;case Ne:case Pe:return Math.ceil(e/4)*Math.ceil(t/4)*16}throw Error(`Unable to determine texture byte length for ${n} format.`)}function Dc(e){switch(e){case u:case d:return{byteLength:1,components:1};case p:case f:case _:return{byteLength:2,components:1};case v:case y:return{byteLength:2,components:4};case h:case m:case g:return{byteLength:4,components:1};case x:case S:return{byteLength:4,components:3}}throw Error(`THREE.TextureUtils: Unknown texture type ${e}.`)}typeof __THREE_DEVTOOLS__<`u`&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent(`register`,{detail:{revision:`187`}})),typeof window<`u`&&(window.__THREE__?L(`WARNING: Multiple instances of Three.js being imported.`):window.__THREE__=`187`);function Oc(){let e=null,t=!1,n=null,r=null;function i(t,a){r=e.requestAnimationFrame(i),n(t,a)}return{start:function(){t!==!0&&n!==null&&e!==null&&(r=e.requestAnimationFrame(i),t=!0)},stop:function(){e!==null&&e.cancelAnimationFrame(r),t=!1},setAnimationLoop:function(e){n=e},setContext:function(t){e=t}}}function kc(e){let t=new WeakMap;function n(t,n){let r=t.array,i=t.usage,a=r.byteLength,o=e.createBuffer();e.bindBuffer(n,o),e.bufferData(n,r,i),t.onUploadCallback();let s;if(r instanceof Float32Array)s=e.FLOAT;else if(typeof Float16Array<`u`&&r instanceof Float16Array)s=e.HALF_FLOAT;else if(r instanceof Uint16Array)s=t.isFloat16BufferAttribute?e.HALF_FLOAT:e.UNSIGNED_SHORT;else if(r instanceof Int16Array)s=e.SHORT;else if(r instanceof Uint32Array)s=e.UNSIGNED_INT;else if(r instanceof Int32Array)s=e.INT;else if(r instanceof Int8Array)s=e.BYTE;else if(r instanceof Uint8Array)s=e.UNSIGNED_BYTE;else if(r instanceof Uint8ClampedArray)s=e.UNSIGNED_BYTE;else throw Error(`THREE.WebGLAttributes: Unsupported buffer data format: `+r);return{buffer:o,type:s,bytesPerElement:r.BYTES_PER_ELEMENT,version:t.version,size:a}}function r(t,n,r){let i=n.array,a=n.updateRanges;if(e.bindBuffer(r,t),a.length===0)e.bufferSubData(r,0,i);else{a.sort((e,t)=>e.start-t.start);let t=0;for(let e=1;e<a.length;e++){let n=a[t],r=a[e];r.start<=n.start+n.count+1?n.count=Math.max(n.count,r.start+r.count-n.start):(++t,a[t]=r)}a.length=t+1;for(let t=0,n=a.length;t<n;t++){let n=a[t];e.bufferSubData(r,n.start*i.BYTES_PER_ELEMENT,i,n.start,n.count)}n.clearUpdateRanges()}n.onUploadCallback()}function i(e){return e.isInterleavedBufferAttribute&&(e=e.data),t.get(e)}function a(n){n.isInterleavedBufferAttribute&&(n=n.data);let r=t.get(n);r&&(e.deleteBuffer(r.buffer),t.delete(n))}function o(e,i){if(e.isInterleavedBufferAttribute&&(e=e.data),e.isGLBufferAttribute){let n=t.get(e);(!n||n.version<e.version)&&t.set(e,{buffer:e.buffer,type:e.type,bytesPerElement:e.elementSize,version:e.version});return}let a=t.get(e);if(a===void 0)t.set(e,n(e,i));else if(a.version<e.version){if(a.size!==e.array.byteLength)throw Error(`THREE.WebGLAttributes: The size of the buffer attribute's array buffer does not match the original size. Resizing buffer attributes is not supported.`);r(a.buffer,e,i),a.version=e.version}}return{get:i,remove:a,update:o}}var Ac={alphahash_fragment:`#ifdef USE_ALPHAHASH
	if ( diffuseColor.a < getAlphaHashThreshold( vPosition ) ) discard;
#endif`,alphahash_pars_fragment:`#ifdef USE_ALPHAHASH
	const float ALPHA_HASH_SCALE = 0.05;
	float hash2D( vec2 value ) {
		return fract( 1.0e4 * sin( 17.0 * value.x + 0.1 * value.y ) * ( 0.1 + abs( sin( 13.0 * value.y + value.x ) ) ) );
	}
	float hash3D( vec3 value ) {
		return hash2D( vec2( hash2D( value.xy ), value.z ) );
	}
	float getAlphaHashThreshold( vec3 position ) {
		float maxDeriv = max(
			length( dFdx( position.xyz ) ),
			length( dFdy( position.xyz ) )
		);
		float pixScale = 1.0 / ( ALPHA_HASH_SCALE * maxDeriv );
		vec2 pixScales = vec2(
			exp2( floor( log2( pixScale ) ) ),
			exp2( ceil( log2( pixScale ) ) )
		);
		vec2 alpha = vec2(
			hash3D( floor( pixScales.x * position.xyz ) ),
			hash3D( floor( pixScales.y * position.xyz ) )
		);
		float lerpFactor = fract( log2( pixScale ) );
		float x = ( 1.0 - lerpFactor ) * alpha.x + lerpFactor * alpha.y;
		float a = min( lerpFactor, 1.0 - lerpFactor );
		vec3 cases = vec3(
			x * x / ( 2.0 * a * ( 1.0 - a ) ),
			( x - 0.5 * a ) / ( 1.0 - a ),
			1.0 - ( ( 1.0 - x ) * ( 1.0 - x ) / ( 2.0 * a * ( 1.0 - a ) ) )
		);
		float threshold = ( x < ( 1.0 - a ) )
			? ( ( x < a ) ? cases.x : cases.y )
			: cases.z;
		return clamp( threshold , 1.0e-6, 1.0 );
	}
#endif`,alphamap_fragment:`#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, vAlphaMapUv ).g;
#endif`,alphamap_pars_fragment:`#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,alphatest_fragment:`#ifdef USE_ALPHATEST
	#ifdef ALPHA_TO_COVERAGE
	diffuseColor.a = smoothstep( alphaTest, alphaTest + fwidth( diffuseColor.a ), diffuseColor.a );
	if ( diffuseColor.a == 0.0 ) discard;
	#else
	if ( diffuseColor.a < alphaTest ) discard;
	#endif
#endif`,alphatest_pars_fragment:`#ifdef USE_ALPHATEST
	uniform float alphaTest;
#endif`,aomap_fragment:`#ifdef USE_AOMAP
	float ambientOcclusion = ( texture2D( aoMap, vAoMapUv ).r - 1.0 ) * aoMapIntensity + 1.0;
	reflectedLight.indirectDiffuse *= ambientOcclusion;
	#if defined( USE_CLEARCOAT ) 
		clearcoatSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_SHEEN ) 
		sheenSpecularIndirect *= ambientOcclusion;
	#endif
	#if defined( USE_ENVMAP ) && defined( STANDARD )
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		reflectedLight.indirectSpecular *= computeSpecularOcclusion( dotNV, ambientOcclusion, material.roughness );
	#endif
#endif`,aomap_pars_fragment:`#ifdef USE_AOMAP
	uniform sampler2D aoMap;
	uniform float aoMapIntensity;
#endif`,batching_pars_vertex:`#ifdef USE_BATCHING
	#if ! defined( GL_ANGLE_multi_draw )
	#define gl_DrawID _gl_DrawID
	uniform int _gl_DrawID;
	#endif
	uniform highp sampler2D batchingTexture;
	uniform highp usampler2D batchingIdTexture;
	mat4 getBatchingMatrix( const in float i ) {
		int size = textureSize( batchingTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( batchingTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( batchingTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( batchingTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( batchingTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
	float getIndirectIndex( const in int i ) {
		int size = textureSize( batchingIdTexture, 0 ).x;
		int x = i % size;
		int y = i / size;
		return float( texelFetch( batchingIdTexture, ivec2( x, y ), 0 ).r );
	}
#endif
#ifdef USE_BATCHING_COLOR
	uniform sampler2D batchingColorTexture;
	vec4 getBatchingColor( const in float i ) {
		int size = textureSize( batchingColorTexture, 0 ).x;
		int j = int( i );
		int x = j % size;
		int y = j / size;
		return texelFetch( batchingColorTexture, ivec2( x, y ), 0 );
	}
#endif`,batching_vertex:`#ifdef USE_BATCHING
	mat4 batchingMatrix = getBatchingMatrix( getIndirectIndex( gl_DrawID ) );
#endif`,begin_vertex:`vec3 transformed = vec3( position );
#ifdef USE_ALPHAHASH
	vPosition = vec3( position );
#endif`,beginnormal_vertex:`vec3 objectNormal = vec3( normal );
#ifdef USE_TANGENT
	vec3 objectTangent = vec3( tangent.xyz );
#endif`,bsdfs:`float G_BlinnPhong_Implicit( ) {
	return 0.25;
}
float D_BlinnPhong( const in float shininess, const in float dotNH ) {
	return RECIPROCAL_PI * ( shininess * 0.5 + 1.0 ) * pow( dotNH, shininess );
}
vec3 BRDF_BlinnPhong( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in vec3 specularColor, const in float shininess ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( specularColor, 1.0, dotVH );
	float G = G_BlinnPhong_Implicit( );
	float D = D_BlinnPhong( shininess, dotNH );
	return F * ( G * D );
} // validated`,iridescence_fragment:`#ifdef USE_IRIDESCENCE
	const mat3 XYZ_TO_REC709 = mat3(
		 3.2404542, -0.9692660,  0.0556434,
		-1.5371385,  1.8760108, -0.2040259,
		-0.4985314,  0.0415560,  1.0572252
	);
	vec3 Fresnel0ToIor( vec3 fresnel0 ) {
		vec3 sqrtF0 = sqrt( fresnel0 );
		return ( vec3( 1.0 ) + sqrtF0 ) / ( vec3( 1.0 ) - sqrtF0 );
	}
	vec3 IorToFresnel0( vec3 transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - vec3( incidentIor ) ) / ( transmittedIor + vec3( incidentIor ) ) );
	}
	float IorToFresnel0( float transmittedIor, float incidentIor ) {
		return pow2( ( transmittedIor - incidentIor ) / ( transmittedIor + incidentIor ));
	}
	vec3 evalSensitivity( float OPD, vec3 shift ) {
		float phase = 2.0 * PI * OPD * 1.0e-9;
		vec3 val = vec3( 5.4856e-13, 4.4201e-13, 5.2481e-13 );
		vec3 pos = vec3( 1.6810e+06, 1.7953e+06, 2.2084e+06 );
		vec3 var = vec3( 4.3278e+09, 9.3046e+09, 6.6121e+09 );
		vec3 xyz = val * sqrt( 2.0 * PI * var ) * cos( pos * phase + shift ) * exp( - pow2( phase ) * var );
		xyz.x += 9.7470e-14 * sqrt( 2.0 * PI * 4.5282e+09 ) * cos( 2.2399e+06 * phase + shift[ 0 ] ) * exp( - 4.5282e+09 * pow2( phase ) );
		xyz /= 1.0685e-7;
		vec3 rgb = XYZ_TO_REC709 * xyz;
		return rgb;
	}
	vec3 evalIridescence( float outsideIOR, float eta2, float cosTheta1, float thinFilmThickness, vec3 baseF0 ) {
		vec3 I;
		float iridescenceIOR = mix( outsideIOR, eta2, smoothstep( 0.0, 0.03, thinFilmThickness ) );
		float sinTheta2Sq = pow2( outsideIOR / iridescenceIOR ) * ( 1.0 - pow2( cosTheta1 ) );
		float cosTheta2Sq = 1.0 - sinTheta2Sq;
		if ( cosTheta2Sq < 0.0 ) {
			return vec3( 1.0 );
		}
		float cosTheta2 = sqrt( cosTheta2Sq );
		float R0 = IorToFresnel0( iridescenceIOR, outsideIOR );
		float R12 = F_Schlick( R0, 1.0, cosTheta1 );
		float T121 = 1.0 - R12;
		float phi12 = 0.0;
		if ( iridescenceIOR < outsideIOR ) phi12 = PI;
		float phi21 = PI - phi12;
		vec3 baseIOR = Fresnel0ToIor( clamp( baseF0, 0.0, 0.9999 ) );		vec3 R1 = IorToFresnel0( baseIOR, iridescenceIOR );
		vec3 R23 = F_Schlick( R1, 1.0, cosTheta2 );
		vec3 phi23 = vec3( 0.0 );
		if ( baseIOR[ 0 ] < iridescenceIOR ) phi23[ 0 ] = PI;
		if ( baseIOR[ 1 ] < iridescenceIOR ) phi23[ 1 ] = PI;
		if ( baseIOR[ 2 ] < iridescenceIOR ) phi23[ 2 ] = PI;
		float OPD = 2.0 * iridescenceIOR * thinFilmThickness * cosTheta2;
		vec3 phi = vec3( phi21 ) + phi23;
		vec3 R123 = clamp( R12 * R23, 1e-5, 0.9999 );
		vec3 r123 = sqrt( R123 );
		vec3 Rs = pow2( T121 ) * R23 / ( vec3( 1.0 ) - R123 );
		vec3 C0 = R12 + Rs;
		I = C0;
		vec3 Cm = Rs - T121;
		for ( int m = 1; m <= 2; ++ m ) {
			Cm *= r123;
			vec3 Sm = 2.0 * evalSensitivity( float( m ) * OPD, float( m ) * phi );
			I += Cm * Sm;
		}
		return max( I, vec3( 0.0 ) );
	}
#endif`,bumpmap_pars_fragment:`#ifdef USE_BUMPMAP
	uniform sampler2D bumpMap;
	uniform float bumpScale;
	vec2 dHdxy_fwd() {
		vec2 dSTdx = dFdx( vBumpMapUv );
		vec2 dSTdy = dFdy( vBumpMapUv );
		float Hll = bumpScale * texture2D( bumpMap, vBumpMapUv ).x;
		float dBx = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdx ).x - Hll;
		float dBy = bumpScale * texture2D( bumpMap, vBumpMapUv + dSTdy ).x - Hll;
		return vec2( dBx, dBy );
	}
	vec3 perturbNormalArb( vec3 surf_pos, vec3 surf_norm, vec2 dHdxy, float faceDirection ) {
		vec3 vSigmaX = normalize( dFdx( surf_pos.xyz ) );
		vec3 vSigmaY = normalize( dFdy( surf_pos.xyz ) );
		vec3 vN = surf_norm;
		vec3 R1 = cross( vSigmaY, vN );
		vec3 R2 = cross( vN, vSigmaX );
		float fDet = dot( vSigmaX, R1 ) * faceDirection;
		vec3 vGrad = sign( fDet ) * ( dHdxy.x * R1 + dHdxy.y * R2 );
		return normalize( abs( fDet ) * surf_norm - vGrad );
	}
#endif`,clipping_planes_fragment:`#if NUM_CLIPPING_PLANES > 0
	vec4 plane;
	#ifdef ALPHA_TO_COVERAGE
		float distanceToPlane, distanceGradient;
		float clipOpacity = 1.0;
		#pragma unroll_loop_start
		for ( int i = 0; i < UNION_CLIPPING_PLANES; i ++ ) {
			plane = clippingPlanes[ i ];
			distanceToPlane = - dot( vClipPosition, plane.xyz ) + plane.w;
			distanceGradient = fwidth( distanceToPlane ) / 2.0;
			clipOpacity *= smoothstep( - distanceGradient, distanceGradient, distanceToPlane );
			if ( clipOpacity == 0.0 ) discard;
		}
		#pragma unroll_loop_end
		#if UNION_CLIPPING_PLANES < NUM_CLIPPING_PLANES
			float unionClipOpacity = 1.0;
			#pragma unroll_loop_start
			for ( int i = UNION_CLIPPING_PLANES; i < NUM_CLIPPING_PLANES; i ++ ) {
				plane = clippingPlanes[ i ];
				distanceToPlane = - dot( vClipPosition, plane.xyz ) + plane.w;
				distanceGradient = fwidth( distanceToPlane ) / 2.0;
				unionClipOpacity *= 1.0 - smoothstep( - distanceGradient, distanceGradient, distanceToPlane );
			}
			#pragma unroll_loop_end
			clipOpacity *= 1.0 - unionClipOpacity;
		#endif
		diffuseColor.a *= clipOpacity;
		if ( diffuseColor.a == 0.0 ) discard;
	#else
		#pragma unroll_loop_start
		for ( int i = 0; i < UNION_CLIPPING_PLANES; i ++ ) {
			plane = clippingPlanes[ i ];
			if ( dot( vClipPosition, plane.xyz ) > plane.w ) discard;
		}
		#pragma unroll_loop_end
		#if UNION_CLIPPING_PLANES < NUM_CLIPPING_PLANES
			bool clipped = true;
			#pragma unroll_loop_start
			for ( int i = UNION_CLIPPING_PLANES; i < NUM_CLIPPING_PLANES; i ++ ) {
				plane = clippingPlanes[ i ];
				clipped = ( dot( vClipPosition, plane.xyz ) > plane.w ) && clipped;
			}
			#pragma unroll_loop_end
			if ( clipped ) discard;
		#endif
	#endif
#endif`,clipping_planes_pars_fragment:`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
	uniform vec4 clippingPlanes[ NUM_CLIPPING_PLANES ];
#endif`,clipping_planes_pars_vertex:`#if NUM_CLIPPING_PLANES > 0
	varying vec3 vClipPosition;
#endif`,clipping_planes_vertex:`#if NUM_CLIPPING_PLANES > 0
	vClipPosition = - mvPosition.xyz;
#endif`,color_fragment:`#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
	diffuseColor *= vColor;
#endif`,color_pars_fragment:`#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA )
	varying vec4 vColor;
#endif`,color_pars_vertex:`#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR ) || defined( USE_BATCHING_COLOR )
	varying vec4 vColor;
#endif`,color_vertex:`#if defined( USE_COLOR ) || defined( USE_COLOR_ALPHA ) || defined( USE_INSTANCING_COLOR ) || defined( USE_BATCHING_COLOR )
	vColor = vec4( 1.0 );
#endif
#ifdef USE_COLOR_ALPHA
	vColor *= color;
#elif defined( USE_COLOR )
	vColor.rgb *= color;
#endif
#ifdef USE_INSTANCING_COLOR
	vColor.rgb *= instanceColor.rgb;
#endif
#ifdef USE_BATCHING_COLOR
	vColor *= getBatchingColor( getIndirectIndex( gl_DrawID ) );
#endif`,common:`#define PI 3.141592653589793
#define PI2 6.283185307179586
#define PI_HALF 1.5707963267948966
#define RECIPROCAL_PI 0.3183098861837907
#define RECIPROCAL_PI2 0.15915494309189535
#define EPSILON 1e-6
#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
#define whiteComplement( a ) ( 1.0 - saturate( a ) )
float pow2( const in float x ) { return x*x; }
vec3 pow2( const in vec3 x ) { return x*x; }
float pow3( const in float x ) { return x*x*x; }
float pow4( const in float x ) { float x2 = x*x; return x2*x2; }
float max3( const in vec3 v ) { return max( max( v.x, v.y ), v.z ); }
float average( const in vec3 v ) { return dot( v, vec3( 0.3333333 ) ); }
highp float rand( const in vec2 uv ) {
	const highp float a = 12.9898, b = 78.233, c = 43758.5453;
	highp float dt = dot( uv.xy, vec2( a,b ) ), sn = mod( dt, PI );
	return fract( sin( sn ) * c );
}
#ifdef HIGH_PRECISION
	float precisionSafeLength( vec3 v ) { return length( v ); }
#else
	float precisionSafeLength( vec3 v ) {
		float maxComponent = max3( abs( v ) );
		return length( v / maxComponent ) * maxComponent;
	}
#endif
struct IncidentLight {
	vec3 color;
	vec3 direction;
	bool visible;
};
struct ReflectedLight {
	vec3 directDiffuse;
	vec3 directSpecular;
	vec3 indirectDiffuse;
	vec3 indirectSpecular;
};
#ifdef USE_ALPHAHASH
	varying vec3 vPosition;
#endif
vec3 transformDirection( in vec3 dir, in mat4 matrix ) {
	return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );
}
#define inverseTransformDirection transformDirectionByInverseViewMatrix
vec3 transformNormalByInverseViewMatrix( in vec3 normal, in mat4 viewMatrix ) {
	return normalize( ( vec4( normal, 0.0 ) * viewMatrix ).xyz );
}
vec3 transformDirectionByInverseViewMatrix( in vec3 dir, in mat4 viewMatrix ) {
	return normalize( ( vec4( dir, 0.0 ) * viewMatrix ).xyz );
}
bool isPerspectiveMatrix( mat4 m ) {
	return m[ 2 ][ 3 ] == - 1.0;
}
vec2 equirectUv( in vec3 dir ) {
	float u = atan( dir.z, dir.x ) * RECIPROCAL_PI2 + 0.5;
	float v = asin( clamp( dir.y, - 1.0, 1.0 ) ) * RECIPROCAL_PI + 0.5;
	return vec2( u, v );
}
vec3 BRDF_Lambert( const in vec3 diffuseColor ) {
	return RECIPROCAL_PI * diffuseColor;
}
vec3 F_Schlick( const in vec3 f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
}
float F_Schlick( const in float f0, const in float f90, const in float dotVH ) {
	float fresnel = exp2( ( - 5.55473 * dotVH - 6.98316 ) * dotVH );
	return f0 * ( 1.0 - fresnel ) + ( f90 * fresnel );
} // validated`,defaultnormal_vertex:`vec3 transformedNormal = objectNormal;
#ifdef USE_TANGENT
	vec3 transformedTangent = objectTangent;
#endif
#ifdef USE_BATCHING
	mat3 bm = mat3( batchingMatrix );
	transformedNormal /= vec3( dot( bm[ 0 ], bm[ 0 ] ), dot( bm[ 1 ], bm[ 1 ] ), dot( bm[ 2 ], bm[ 2 ] ) );
	transformedNormal = bm * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = bm * transformedTangent;
	#endif
#endif
#ifdef USE_INSTANCING
	mat3 im = mat3( instanceMatrix );
	transformedNormal /= vec3( dot( im[ 0 ], im[ 0 ] ), dot( im[ 1 ], im[ 1 ] ), dot( im[ 2 ], im[ 2 ] ) );
	transformedNormal = im * transformedNormal;
	#ifdef USE_TANGENT
		transformedTangent = im * transformedTangent;
	#endif
#endif
transformedNormal = normalMatrix * transformedNormal;
#ifdef FLIP_SIDED
	transformedNormal = - transformedNormal;
#endif
#ifdef USE_TANGENT
	transformedTangent = ( modelViewMatrix * vec4( transformedTangent, 0.0 ) ).xyz;
#endif`,displacementmap_pars_vertex:`#ifdef USE_DISPLACEMENTMAP
	uniform sampler2D displacementMap;
	uniform float displacementScale;
	uniform float displacementBias;
#endif`,displacementmap_vertex:`#ifdef USE_DISPLACEMENTMAP
	transformed += normalize( objectNormal ) * ( texture2D( displacementMap, vDisplacementMapUv ).x * displacementScale + displacementBias );
#endif`,emissivemap_fragment:`#ifdef USE_EMISSIVEMAP
	vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );
	#ifdef DECODE_VIDEO_TEXTURE_EMISSIVE
		emissiveColor = sRGBTransferEOTF( emissiveColor );
	#endif
	totalEmissiveRadiance *= emissiveColor.rgb;
#endif`,emissivemap_pars_fragment:`#ifdef USE_EMISSIVEMAP
	uniform sampler2D emissiveMap;
#endif`,colorspace_fragment:`gl_FragColor = linearToOutputTexel( gl_FragColor );`,colorspace_pars_fragment:`vec4 LinearTransferOETF( in vec4 value ) {
	return value;
}
vec4 sRGBTransferEOTF( in vec4 value ) {
	return vec4( mix( pow( value.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), value.rgb * 0.0773993808, vec3( lessThanEqual( value.rgb, vec3( 0.04045 ) ) ) ), value.a );
}
vec4 sRGBTransferOETF( in vec4 value ) {
	return vec4( mix( pow( value.rgb, vec3( 0.41666 ) ) * 1.055 - vec3( 0.055 ), value.rgb * 12.92, vec3( lessThanEqual( value.rgb, vec3( 0.0031308 ) ) ) ), value.a );
}`,envmap_fragment:`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vec3 cameraToFrag;
		if ( isOrthographic ) {
			cameraToFrag = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToFrag = normalize( vWorldPosition - cameraPosition );
		}
		vec3 worldNormal = transformNormalByInverseViewMatrix( normal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vec3 reflectVec = reflect( cameraToFrag, worldNormal );
		#else
			vec3 reflectVec = refract( cameraToFrag, worldNormal, refractionRatio );
		#endif
	#else
		vec3 reflectVec = vReflect;
	#endif
	#ifdef ENVMAP_TYPE_CUBE
		vec4 envColor = textureCube( envMap, envMapRotation * reflectVec );
		#ifdef ENVMAP_BLENDING_MULTIPLY
			outgoingLight = mix( outgoingLight, outgoingLight * envColor.xyz, specularStrength * reflectivity );
		#elif defined( ENVMAP_BLENDING_MIX )
			outgoingLight = mix( outgoingLight, envColor.xyz, specularStrength * reflectivity );
		#elif defined( ENVMAP_BLENDING_ADD )
			outgoingLight += envColor.xyz * specularStrength * reflectivity;
		#endif
	#endif
#endif`,envmap_common_pars_fragment:`#ifdef USE_ENVMAP
	uniform float envMapIntensity;
	uniform mat3 envMapRotation;
	uniform samplerCube envMap;
	#ifdef ENVMAP_TYPE_PMREM
		float roughnessToMip( const in float roughness ) {
			float r = clamp( roughness, 0.0, 1.0 );
			return ENVMAP_MAX_LOD * r * ( 2.0 - r );
		}
	#endif
#endif`,envmap_pars_fragment:`#ifdef USE_ENVMAP
	uniform float reflectivity;
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS
		varying vec3 vWorldPosition;
		uniform float refractionRatio;
	#else
		varying vec3 vReflect;
	#endif
#endif`,envmap_pars_vertex:`#ifdef USE_ENVMAP
	#if defined( USE_BUMPMAP ) || defined( USE_NORMALMAP ) || defined( PHONG ) || defined( LAMBERT )
		#define ENV_WORLDPOS
	#endif
	#ifdef ENV_WORLDPOS
		
		varying vec3 vWorldPosition;
	#else
		varying vec3 vReflect;
		uniform float refractionRatio;
	#endif
#endif`,envmap_physical_pars_fragment:`#ifdef USE_ENVMAP
	vec3 getIBLIrradiance( const in vec3 normal ) {
		#ifdef ENVMAP_TYPE_PMREM
			vec3 worldNormal = transformNormalByInverseViewMatrix( normal, viewMatrix );
			vec4 envMapColor = textureLod( envMap, envMapRotation * worldNormal, ENVMAP_MAX_LOD );
			return PI * envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	vec3 getIBLRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness ) {
		#ifdef ENVMAP_TYPE_PMREM
			vec3 reflectVec = reflect( - viewDir, normal );
			reflectVec = normalize( mix( reflectVec, normal, pow4( roughness ) ) );
			reflectVec = transformDirectionByInverseViewMatrix( reflectVec, viewMatrix );
			vec4 envMapColor = textureLod( envMap, envMapRotation * reflectVec, roughnessToMip( roughness ) );
			return envMapColor.rgb * envMapIntensity;
		#else
			return vec3( 0.0 );
		#endif
	}
	#ifdef USE_RETROREFLECTION
		vec3 getIBLRetroRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness ) {
			#ifdef ENVMAP_TYPE_PMREM
				vec3 retroVec = normalize( mix( viewDir, normal, pow4( roughness ) ) );
				retroVec = transformDirectionByInverseViewMatrix( retroVec, viewMatrix );
				vec4 envMapColor = textureLod( envMap, envMapRotation * retroVec, roughnessToMip( roughness ) );
				return envMapColor.rgb * envMapIntensity;
			#else
				return vec3( 0.0 );
			#endif
		}
	#endif
	#ifdef USE_ANISOTROPY
		vec3 getIBLAnisotropyRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness, const in vec3 bitangent, const in float anisotropy ) {
			#ifdef ENVMAP_TYPE_PMREM
				vec3 bentNormal = cross( bitangent, viewDir );
				bentNormal = normalize( cross( bentNormal, bitangent ) );
				bentNormal = normalize( mix( bentNormal, normal, pow2( pow2( 1.0 - anisotropy * ( 1.0 - roughness ) ) ) ) );
				return getIBLRadiance( viewDir, bentNormal, roughness );
			#else
				return vec3( 0.0 );
			#endif
		}
		#ifdef USE_RETROREFLECTION
			vec3 getIBLAnisotropyRetroRadiance( const in vec3 viewDir, const in vec3 normal, const in float roughness, const in vec3 bitangent, const in float anisotropy ) {
				#ifdef ENVMAP_TYPE_PMREM
					vec3 bentNormal = cross( bitangent, viewDir );
					bentNormal = normalize( cross( bentNormal, bitangent ) );
					bentNormal = normalize( mix( bentNormal, normal, pow2( pow2( 1.0 - anisotropy * ( 1.0 - roughness ) ) ) ) );
					return getIBLRetroRadiance( viewDir, bentNormal, roughness );
				#else
					return vec3( 0.0 );
				#endif
			}
		#endif
	#endif
#endif`,envmap_vertex:`#ifdef USE_ENVMAP
	#ifdef ENV_WORLDPOS
		vWorldPosition = worldPosition.xyz;
	#else
		vec3 cameraToVertex;
		if ( isOrthographic ) {
			cameraToVertex = normalize( vec3( - viewMatrix[ 0 ][ 2 ], - viewMatrix[ 1 ][ 2 ], - viewMatrix[ 2 ][ 2 ] ) );
		} else {
			cameraToVertex = normalize( worldPosition.xyz - cameraPosition );
		}
		vec3 worldNormal = transformNormalByInverseViewMatrix( transformedNormal, viewMatrix );
		#ifdef ENVMAP_MODE_REFLECTION
			vReflect = reflect( cameraToVertex, worldNormal );
		#else
			vReflect = refract( cameraToVertex, worldNormal, refractionRatio );
		#endif
	#endif
#endif`,fog_vertex:`#ifdef USE_FOG
	vFogDepth = - mvPosition.z;
#endif`,fog_pars_vertex:`#ifdef USE_FOG
	varying float vFogDepth;
#endif`,fog_fragment:`#ifdef USE_FOG
	#ifdef FOG_EXP2
		float fogFactor = 1.0 - exp( - fogDensity * fogDensity * vFogDepth * vFogDepth );
	#else
		float fogFactor = smoothstep( fogNear, fogFar, vFogDepth );
	#endif
	gl_FragColor.rgb = mix( gl_FragColor.rgb, fogColor, fogFactor );
#endif`,fog_pars_fragment:`#ifdef USE_FOG
	uniform vec3 fogColor;
	varying float vFogDepth;
	#ifdef FOG_EXP2
		uniform float fogDensity;
	#else
		uniform float fogNear;
		uniform float fogFar;
	#endif
#endif`,gradientmap_pars_fragment:`#ifdef USE_GRADIENTMAP
	uniform sampler2D gradientMap;
#endif
vec3 getGradientIrradiance( vec3 normal, vec3 lightDirection ) {
	float dotNL = dot( normal, lightDirection );
	vec2 coord = vec2( dotNL * 0.5 + 0.5, 0.0 );
	#ifdef USE_GRADIENTMAP
		return vec3( texture2D( gradientMap, coord ).r );
	#else
		vec2 fw = fwidth( coord ) * 0.5;
		return mix( vec3( 0.7 ), vec3( 1.0 ), smoothstep( 0.7 - fw.x, 0.7 + fw.x, coord.x ) );
	#endif
}`,lightmap_pars_fragment:`#ifdef USE_LIGHTMAP
	uniform sampler2D lightMap;
	uniform float lightMapIntensity;
#endif`,lights_lambert_fragment:`LambertMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularStrength = specularStrength;`,lights_lambert_pars_fragment:`varying vec3 vViewPosition;
struct LambertMaterial {
	vec3 diffuseColor;
	float specularStrength;
};
void RE_Direct_Lambert( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Lambert( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in LambertMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Lambert
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Lambert`,lights_pars_begin:`uniform bool receiveShadow;
uniform vec3 ambientLightColor;
#if defined( USE_LIGHT_PROBES )
	uniform vec3 lightProbe[ 9 ];
#endif
vec3 shGetIrradianceAt( in vec3 normal, in vec3 shCoefficients[ 9 ] ) {
	float x = normal.x, y = normal.y, z = normal.z;
	vec3 result = shCoefficients[ 0 ] * 0.886227;
	result += shCoefficients[ 1 ] * 2.0 * 0.511664 * y;
	result += shCoefficients[ 2 ] * 2.0 * 0.511664 * z;
	result += shCoefficients[ 3 ] * 2.0 * 0.511664 * x;
	result += shCoefficients[ 4 ] * 2.0 * 0.429043 * x * y;
	result += shCoefficients[ 5 ] * 2.0 * 0.429043 * y * z;
	result += shCoefficients[ 6 ] * ( 0.743125 * z * z - 0.247708 );
	result += shCoefficients[ 7 ] * 2.0 * 0.429043 * x * z;
	result += shCoefficients[ 8 ] * 0.429043 * ( x * x - y * y );
	return result;
}
vec3 getLightProbeIrradiance( const in vec3 lightProbe[ 9 ], const in vec3 normal ) {
	vec3 worldNormal = transformNormalByInverseViewMatrix( normal, viewMatrix );
	vec3 irradiance = shGetIrradianceAt( worldNormal, lightProbe );
	return irradiance;
}
vec3 getAmbientLightIrradiance( const in vec3 ambientLightColor ) {
	vec3 irradiance = ambientLightColor;
	return irradiance;
}
float getDistanceAttenuation( const in float lightDistance, const in float cutoffDistance, const in float decayExponent ) {
	float distanceFalloff = 1.0 / max( pow( lightDistance, decayExponent ), 0.01 );
	if ( cutoffDistance > 0.0 ) {
		distanceFalloff *= pow2( saturate( 1.0 - pow4( lightDistance / cutoffDistance ) ) );
	}
	return distanceFalloff;
}
float getSpotAttenuation( const in float coneCosine, const in float penumbraCosine, const in float angleCosine ) {
	return smoothstep( coneCosine, penumbraCosine, angleCosine );
}
#if NUM_SUN_LIGHTS > 0
	struct SunLight {
		vec3 direction;
		vec3 color;
	};
	uniform SunLight sunLights[ NUM_SUN_LIGHTS ];
	void getSunLightInfo( const in SunLight sunLight, out IncidentLight light ) {
		light.color = sunLight.color;
		light.direction = sunLight.direction;
		light.visible = true;
	}
#endif
#if NUM_DIR_LIGHTS > 0
	struct DirectionalLight {
		vec3 direction;
		vec3 color;
	};
	uniform DirectionalLight directionalLights[ NUM_DIR_LIGHTS ];
	void getDirectionalLightInfo( const in DirectionalLight directionalLight, out IncidentLight light ) {
		light.color = directionalLight.color;
		light.direction = directionalLight.direction;
		light.visible = true;
	}
#endif
#if NUM_POINT_LIGHTS > 0
	struct PointLight {
		vec3 position;
		vec3 color;
		float distance;
		float decay;
	};
	uniform PointLight pointLights[ NUM_POINT_LIGHTS ];
	void getPointLightInfo( const in PointLight pointLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = pointLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float lightDistance = length( lVector );
		light.color = pointLight.color;
		light.color *= getDistanceAttenuation( lightDistance, pointLight.distance, pointLight.decay );
		light.visible = ( light.color != vec3( 0.0 ) );
	}
#endif
#if NUM_SPOT_LIGHTS > 0
	struct SpotLight {
		vec3 position;
		vec3 direction;
		vec3 color;
		float distance;
		float decay;
		float coneCos;
		float penumbraCos;
	};
	uniform SpotLight spotLights[ NUM_SPOT_LIGHTS ];
	void getSpotLightInfo( const in SpotLight spotLight, const in vec3 geometryPosition, out IncidentLight light ) {
		vec3 lVector = spotLight.position - geometryPosition;
		light.direction = normalize( lVector );
		float angleCos = dot( light.direction, spotLight.direction );
		float spotAttenuation = getSpotAttenuation( spotLight.coneCos, spotLight.penumbraCos, angleCos );
		if ( spotAttenuation > 0.0 ) {
			float lightDistance = length( lVector );
			light.color = spotLight.color * spotAttenuation;
			light.color *= getDistanceAttenuation( lightDistance, spotLight.distance, spotLight.decay );
			light.visible = ( light.color != vec3( 0.0 ) );
		} else {
			light.color = vec3( 0.0 );
			light.visible = false;
		}
	}
#endif
#if NUM_RECT_AREA_LIGHTS > 0
	struct RectAreaLight {
		vec3 color;
		vec3 position;
		vec3 halfWidth;
		vec3 halfHeight;
	};
	uniform sampler2D ltc_1;	uniform sampler2D ltc_2;
	uniform RectAreaLight rectAreaLights[ NUM_RECT_AREA_LIGHTS ];
#endif
#if NUM_HEMI_LIGHTS > 0
	struct HemisphereLight {
		vec3 direction;
		vec3 skyColor;
		vec3 groundColor;
	};
	uniform HemisphereLight hemisphereLights[ NUM_HEMI_LIGHTS ];
	vec3 getHemisphereLightIrradiance( const in HemisphereLight hemiLight, const in vec3 normal ) {
		float dotNL = dot( normal, hemiLight.direction );
		float hemiDiffuseWeight = 0.5 * dotNL + 0.5;
		vec3 irradiance = mix( hemiLight.groundColor, hemiLight.skyColor, hemiDiffuseWeight );
		return irradiance;
	}
#endif
#include <lightprobes_pars_fragment>`,lights_toon_fragment:`ToonMaterial material;
material.diffuseColor = diffuseColor.rgb;`,lights_toon_pars_fragment:`varying vec3 vViewPosition;
struct ToonMaterial {
	vec3 diffuseColor;
};
void RE_Direct_Toon( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 irradiance = getGradientIrradiance( geometryNormal, directLight.direction ) * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
void RE_IndirectDiffuse_Toon( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in ToonMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_Toon
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Toon`,lights_phong_fragment:`BlinnPhongMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.specularColor = specular;
material.specularShininess = shininess;
material.specularStrength = specularStrength;`,lights_phong_pars_fragment:`varying vec3 vViewPosition;
struct BlinnPhongMaterial {
	vec3 diffuseColor;
	vec3 specularColor;
	float specularShininess;
	float specularStrength;
};
void RE_Direct_BlinnPhong( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	reflectedLight.directDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
	reflectedLight.directSpecular += irradiance * BRDF_BlinnPhong( directLight.direction, geometryViewDir, geometryNormal, material.specularColor, material.specularShininess ) * material.specularStrength;
}
void RE_IndirectDiffuse_BlinnPhong( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in BlinnPhongMaterial material, inout ReflectedLight reflectedLight ) {
	reflectedLight.indirectDiffuse += irradiance * BRDF_Lambert( material.diffuseColor );
}
#define RE_Direct				RE_Direct_BlinnPhong
#define RE_IndirectDiffuse		RE_IndirectDiffuse_BlinnPhong`,lights_physical_fragment:`PhysicalMaterial material;
material.diffuseColor = diffuseColor.rgb;
material.diffuseContribution = diffuseColor.rgb * ( 1.0 - metalnessFactor );
material.metalness = metalnessFactor;
vec3 dxy = max( abs( dFdx( nonPerturbedNormal ) ), abs( dFdy( nonPerturbedNormal ) ) );
float geometryRoughness = max( max( dxy.x, dxy.y ), dxy.z );
material.roughness = max( roughnessFactor, 0.045 );
material.roughness += geometryRoughness;
material.roughness = min( material.roughness, 1.0 );
#ifdef USE_DIFFUSE_ROUGHNESS
	float diffuseRoughnessFactor = diffuseRoughness;
	#ifdef USE_DIFFUSE_ROUGHNESSMAP
		diffuseRoughnessFactor *= texture2D( diffuseRoughnessMap, vDiffuseRoughnessMapUv ).r;
	#endif
	material.diffuseRoughness = saturate( diffuseRoughnessFactor );
#endif
#ifdef IOR
	material.ior = ior;
	#ifdef USE_SPECULAR
		float specularIntensityFactor = specularIntensity;
		vec3 specularColorFactor = specularColor;
		#ifdef USE_SPECULAR_COLORMAP
			specularColorFactor *= texture2D( specularColorMap, vSpecularColorMapUv ).rgb;
		#endif
		#ifdef USE_SPECULAR_INTENSITYMAP
			specularIntensityFactor *= texture2D( specularIntensityMap, vSpecularIntensityMapUv ).a;
		#endif
		material.specularF90 = mix( specularIntensityFactor, 1.0, metalnessFactor );
	#else
		float specularIntensityFactor = 1.0;
		vec3 specularColorFactor = vec3( 1.0 );
		material.specularF90 = 1.0;
	#endif
	material.specularColor = min( pow2( ( material.ior - 1.0 ) / ( material.ior + 1.0 ) ) * specularColorFactor, vec3( 1.0 ) ) * specularIntensityFactor;
	material.specularColorBlended = mix( material.specularColor, diffuseColor.rgb, metalnessFactor );
#else
	material.specularColor = vec3( 0.04 );
	material.specularColorBlended = mix( material.specularColor, diffuseColor.rgb, metalnessFactor );
	material.specularF90 = 1.0;
#endif
#ifdef USE_CLEARCOAT
	material.clearcoat = clearcoat;
	material.clearcoatRoughness = clearcoatRoughness;
	material.clearcoatF0 = vec3( 0.04 );
	material.clearcoatF90 = 1.0;
	#ifdef USE_CLEARCOATMAP
		material.clearcoat *= texture2D( clearcoatMap, vClearcoatMapUv ).x;
	#endif
	#ifdef USE_CLEARCOAT_ROUGHNESSMAP
		material.clearcoatRoughness *= texture2D( clearcoatRoughnessMap, vClearcoatRoughnessMapUv ).y;
	#endif
	material.clearcoat = saturate( material.clearcoat );	material.clearcoatRoughness = max( material.clearcoatRoughness, 0.045 );
	material.clearcoatRoughness += geometryRoughness;
	material.clearcoatRoughness = min( material.clearcoatRoughness, 1.0 );
#endif
#ifdef USE_DISPERSION
	material.dispersion = dispersion;
#endif
#ifdef USE_RETROREFLECTION
	material.retroreflectivity = retroreflectivity;
#endif
#ifdef USE_IRIDESCENCE
	material.iridescence = iridescence;
	material.iridescenceIOR = iridescenceIOR;
	#ifdef USE_IRIDESCENCEMAP
		material.iridescence *= texture2D( iridescenceMap, vIridescenceMapUv ).r;
	#endif
	#ifdef USE_IRIDESCENCE_THICKNESSMAP
		material.iridescenceThickness = (iridescenceThicknessMaximum - iridescenceThicknessMinimum) * texture2D( iridescenceThicknessMap, vIridescenceThicknessMapUv ).g + iridescenceThicknessMinimum;
	#else
		material.iridescenceThickness = iridescenceThicknessMaximum;
	#endif
#endif
#ifdef USE_SHEEN
	material.sheenColor = sheenColor;
	#ifdef USE_SHEEN_COLORMAP
		material.sheenColor *= texture2D( sheenColorMap, vSheenColorMapUv ).rgb;
	#endif
	material.sheenRoughness = clamp( sheenRoughness, 0.0001, 1.0 );
	#ifdef USE_SHEEN_ROUGHNESSMAP
		material.sheenRoughness *= texture2D( sheenRoughnessMap, vSheenRoughnessMapUv ).a;
	#endif
#endif
#ifdef USE_ANISOTROPY
	#ifdef USE_ANISOTROPYMAP
		mat2 anisotropyMat = mat2( anisotropyVector.x, anisotropyVector.y, - anisotropyVector.y, anisotropyVector.x );
		vec3 anisotropyPolar = texture2D( anisotropyMap, vAnisotropyMapUv ).rgb;
		vec2 anisotropyV = anisotropyMat * normalize( 2.0 * anisotropyPolar.rg - vec2( 1.0 ) ) * anisotropyPolar.b;
	#else
		vec2 anisotropyV = anisotropyVector;
	#endif
	material.anisotropy = length( anisotropyV );
	if( material.anisotropy == 0.0 ) {
		anisotropyV = vec2( 1.0, 0.0 );
	} else {
		anisotropyV /= material.anisotropy;
		material.anisotropy = saturate( material.anisotropy );
	}
	material.alphaT = mix( pow2( material.roughness ), 1.0, pow2( material.anisotropy ) );
	material.anisotropyT = tbn[ 0 ] * anisotropyV.x + tbn[ 1 ] * anisotropyV.y;
	material.anisotropyB = tbn[ 1 ] * anisotropyV.x - tbn[ 0 ] * anisotropyV.y;
#endif`,lights_physical_pars_fragment:`uniform sampler2D dfgLUT;
struct PhysicalMaterial {
	vec3 diffuseColor;
	vec3 diffuseContribution;
	vec3 specularColor;
	vec3 specularColorBlended;
	float roughness;
	float metalness;
	float specularF90;
	float dispersion;
	vec2 dfg;
	vec3 multiScatteringCompensation;
	#ifdef USE_DIFFUSE_ROUGHNESS
		float diffuseRoughness;
	#endif
	#ifdef USE_RETROREFLECTION
		float retroreflectivity;
	#endif
	#ifdef USE_CLEARCOAT
		float clearcoat;
		float clearcoatRoughness;
		vec3 clearcoatF0;
		float clearcoatF90;
	#endif
	#ifdef USE_IRIDESCENCE
		float iridescence;
		float iridescenceIOR;
		float iridescenceThickness;
		vec3 iridescenceFresnel;
		vec3 iridescenceF0Dielectric;
		vec3 iridescenceF0Metallic;
	#endif
	#ifdef USE_SHEEN
		vec3 sheenColor;
		float sheenRoughness;
	#endif
	#ifdef IOR
		float ior;
	#endif
	#ifdef USE_TRANSMISSION
		float transmission;
		float transmissionAlpha;
		float thickness;
		float attenuationDistance;
		vec3 attenuationColor;
	#endif
	#ifdef USE_ANISOTROPY
		float anisotropy;
		float alphaT;
		vec3 anisotropyT;
		vec3 anisotropyB;
	#endif
};
vec3 clearcoatSpecularDirect = vec3( 0.0 );
vec3 clearcoatSpecularIndirect = vec3( 0.0 );
vec3 sheenSpecularDirect = vec3( 0.0 );
vec3 sheenSpecularIndirect = vec3(0.0 );
vec3 Schlick_to_F0( const in vec3 f, const in float f90, const in float dotVH ) {
    float x = clamp( 1.0 - dotVH, 0.0, 1.0 );
    float x2 = x * x;
    float x5 = clamp( x * x2 * x2, 0.0, 0.9999 );
    return ( f - vec3( f90 ) * x5 ) / ( 1.0 - x5 );
}
#ifdef USE_DIFFUSE_ROUGHNESS
	const float EON_EPSILON = 1e-7;
	float FON_DirectionalAlbedo( const in float mu, const in float roughness, const in float A ) {
		float muComp = 1.0 - mu;
		float gOverPi = muComp * ( 0.0571085289 + muComp * ( 0.491881867 + muComp * ( - 0.332181442 + muComp * 0.0714429953 ) ) );
		return A * ( 1.0 + roughness * gOverPi );
	}
	vec3 BRDF_EON( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in vec3 diffuseColor, const in float roughness ) {
		vec3 rho = saturate( diffuseColor );
		if ( roughness <= EON_EPSILON ) return BRDF_Lambert( rho );
		float dotNL = saturate( dot( normal, lightDir ) );
		float dotNV = saturate( dot( normal, viewDir ) );
		float s = dot( lightDir, viewDir ) - dotNL * dotNV;
		float sOverT = ( s > 0.0 ) ? s / max( max( dotNL, dotNV ), EON_EPSILON ) : s;
		float A = 1.0 / ( 1.0 + ( 0.5 - 2.0 / ( 3.0 * PI ) ) * roughness );
		vec3 singleScatter = rho * RECIPROCAL_PI * A * ( 1.0 + roughness * sOverT );
		float averageAlbedo = A * ( 1.0 + ( 2.0 / 3.0 - 28.0 / ( 15.0 * PI ) ) * roughness );
		float albedoV = FON_DirectionalAlbedo( dotNV, roughness, A );
		float albedoL = FON_DirectionalAlbedo( dotNL, roughness, A );
		vec3 rhoMultiScatter = rho * rho * averageAlbedo / max( vec3( EON_EPSILON ), vec3( 1.0 ) - rho * ( 1.0 - averageAlbedo ) );
		vec3 multiScatter = rhoMultiScatter * RECIPROCAL_PI
			* max( EON_EPSILON, 1.0 - albedoV )
			* max( EON_EPSILON, 1.0 - albedoL )
			/ max( EON_EPSILON, 1.0 - averageAlbedo );
		return singleScatter + multiScatter;
	}
	vec3 EON_DirectionalAlbedo( const in vec3 diffuseColor, const in float roughness, const in float dotNV ) {
		vec3 rho = saturate( diffuseColor );
		if ( roughness <= EON_EPSILON ) return rho;
		float A = 1.0 / ( 1.0 + ( 0.5 - 2.0 / ( 3.0 * PI ) ) * roughness );
		float directionalAlbedo = FON_DirectionalAlbedo( dotNV, roughness, A );
		float averageAlbedo = A * ( 1.0 + ( 2.0 / 3.0 - 28.0 / ( 15.0 * PI ) ) * roughness );
		vec3 rhoMultiScatter = rho * rho * averageAlbedo / max( vec3( EON_EPSILON ), vec3( 1.0 ) - rho * ( 1.0 - averageAlbedo ) );
		return rho * directionalAlbedo + rhoMultiScatter * ( 1.0 - directionalAlbedo );
	}
#endif
float V_GGX_SmithCorrelated( const in float alpha, const in float dotNL, const in float dotNV ) {
	float a2 = pow2( alpha );
	float gv = dotNL * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNV ) );
	float gl = dotNV * sqrt( a2 + ( 1.0 - a2 ) * pow2( dotNL ) );
	return 0.5 / max( gv + gl, EPSILON );
}
float D_GGX( const in float alpha, const in float dotNH ) {
	float a2 = pow2( alpha );
	float denom = pow2( dotNH ) * ( a2 - 1.0 ) + 1.0;
	return RECIPROCAL_PI * a2 / pow2( denom );
}
#ifdef USE_ANISOTROPY
	float V_GGX_SmithCorrelated_Anisotropic( const in float alphaT, const in float alphaB, const in float dotTV, const in float dotBV, const in float dotTL, const in float dotBL, const in float dotNV, const in float dotNL ) {
		float gv = dotNL * length( vec3( alphaT * dotTV, alphaB * dotBV, dotNV ) );
		float gl = dotNV * length( vec3( alphaT * dotTL, alphaB * dotBL, dotNL ) );
		return 0.5 / max( gv + gl, EPSILON );
	}
	float D_GGX_Anisotropic( const in float alphaT, const in float alphaB, const in float dotNH, const in float dotTH, const in float dotBH ) {
		float a2 = alphaT * alphaB;
		highp vec3 v = vec3( alphaB * dotTH, alphaT * dotBH, a2 * dotNH );
		highp float v2 = dot( v, v );
		float w2 = a2 / v2;
		return RECIPROCAL_PI * a2 * pow2 ( w2 );
	}
#endif
#ifdef USE_CLEARCOAT
	vec3 BRDF_GGX_Clearcoat( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material) {
		vec3 f0 = material.clearcoatF0;
		float f90 = material.clearcoatF90;
		float roughness = max( material.clearcoatRoughness, 0.045 );
		float alpha = pow2( roughness );
		vec3 halfDir = normalize( lightDir + viewDir );
		float dotNL = saturate( dot( normal, lightDir ) );
		float dotNV = saturate( dot( normal, viewDir ) );
		float dotNH = saturate( dot( normal, halfDir ) );
		float dotVH = saturate( dot( viewDir, halfDir ) );
		vec3 F = F_Schlick( f0, f90, dotVH );
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
		return F * ( V * D );
	}
#endif
vec3 BRDF_GGX( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, const in PhysicalMaterial material ) {
	vec3 f0 = material.specularColorBlended;
	float f90 = material.specularF90;
	float roughness = max( material.roughness, 0.045 );
	float alpha = pow2( roughness );
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float dotVH = saturate( dot( viewDir, halfDir ) );
	vec3 F = F_Schlick( f0, f90, dotVH );
	#ifdef USE_IRIDESCENCE
		F = mix( F, material.iridescenceFresnel, material.iridescence );
	#endif
	#ifdef USE_ANISOTROPY
		float dotTL = dot( material.anisotropyT, lightDir );
		float dotTV = dot( material.anisotropyT, viewDir );
		float dotTH = dot( material.anisotropyT, halfDir );
		float dotBL = dot( material.anisotropyB, lightDir );
		float dotBV = dot( material.anisotropyB, viewDir );
		float dotBH = dot( material.anisotropyB, halfDir );
		float alphaT = max( material.alphaT, alpha );
		float V = V_GGX_SmithCorrelated_Anisotropic( alphaT, alpha, dotTV, dotBV, dotTL, dotBL, dotNV, dotNL );
		float D = D_GGX_Anisotropic( alphaT, alpha, dotNH, dotTH, dotBH );
	#else
		float V = V_GGX_SmithCorrelated( alpha, dotNL, dotNV );
		float D = D_GGX( alpha, dotNH );
	#endif
	return F * ( V * D );
}
vec2 LTC_Uv( const in vec3 N, const in vec3 V, const in float roughness ) {
	const float LUT_SIZE = 64.0;
	const float LUT_SCALE = ( LUT_SIZE - 1.0 ) / LUT_SIZE;
	const float LUT_BIAS = 0.5 / LUT_SIZE;
	float dotNV = saturate( dot( N, V ) );
	vec2 uv = vec2( roughness, sqrt( 1.0 - dotNV ) );
	uv = uv * LUT_SCALE + LUT_BIAS;
	return uv;
}
float LTC_ClippedSphereFormFactor( const in vec3 f ) {
	float l = length( f );
	return max( ( l * l + f.z ) / ( l + 1.0 ), 0.0 );
}
vec3 LTC_EdgeVectorFormFactor( const in vec3 v1, const in vec3 v2 ) {
	float x = dot( v1, v2 );
	float y = abs( x );
	float a = 0.8543985 + ( 0.4965155 + 0.0145206 * y ) * y;
	float b = 3.4175940 + ( 4.1616724 + y ) * y;
	float v = a / b;
	float theta_sintheta = ( x > 0.0 ) ? v : 0.5 * inversesqrt( max( 1.0 - x * x, 1e-7 ) ) - v;
	return cross( v1, v2 ) * theta_sintheta;
}
vec3 LTC_Evaluate( const in vec3 N, const in vec3 V, const in vec3 P, const in mat3 mInv, const in vec3 rectCoords[ 4 ] ) {
	vec3 v1 = rectCoords[ 1 ] - rectCoords[ 0 ];
	vec3 v2 = rectCoords[ 3 ] - rectCoords[ 0 ];
	vec3 lightNormal = cross( v1, v2 );
	if( dot( lightNormal, P - rectCoords[ 0 ] ) < 0.0 ) return vec3( 0.0 );
	vec3 T1, T2;
	T1 = normalize( V - N * dot( V, N ) );
	T2 = - cross( N, T1 );
	mat3 mat = mInv * transpose( mat3( T1, T2, N ) );
	vec3 coords[ 4 ];
	coords[ 0 ] = mat * ( rectCoords[ 0 ] - P );
	coords[ 1 ] = mat * ( rectCoords[ 1 ] - P );
	coords[ 2 ] = mat * ( rectCoords[ 2 ] - P );
	coords[ 3 ] = mat * ( rectCoords[ 3 ] - P );
	coords[ 0 ] = normalize( coords[ 0 ] );
	coords[ 1 ] = normalize( coords[ 1 ] );
	coords[ 2 ] = normalize( coords[ 2 ] );
	coords[ 3 ] = normalize( coords[ 3 ] );
	vec3 vectorFormFactor = vec3( 0.0 );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 0 ], coords[ 1 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 1 ], coords[ 2 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 2 ], coords[ 3 ] );
	vectorFormFactor += LTC_EdgeVectorFormFactor( coords[ 3 ], coords[ 0 ] );
	float result = LTC_ClippedSphereFormFactor( vectorFormFactor );
	return vec3( result );
}
#if defined( USE_SHEEN )
float D_Charlie( float roughness, float dotNH ) {
	float alpha = pow2( roughness );
	float invAlpha = 1.0 / alpha;
	float cos2h = dotNH * dotNH;
	float sin2h = max( 1.0 - cos2h, 0.0078125 );
	return ( 2.0 + invAlpha ) * pow( sin2h, invAlpha * 0.5 ) / ( 2.0 * PI );
}
float V_Neubelt( float dotNV, float dotNL ) {
	return saturate( 1.0 / ( 4.0 * ( dotNL + dotNV - dotNL * dotNV ) ) );
}
vec3 BRDF_Sheen( const in vec3 lightDir, const in vec3 viewDir, const in vec3 normal, vec3 sheenColor, const in float sheenRoughness ) {
	vec3 halfDir = normalize( lightDir + viewDir );
	float dotNL = saturate( dot( normal, lightDir ) );
	float dotNV = saturate( dot( normal, viewDir ) );
	float dotNH = saturate( dot( normal, halfDir ) );
	float D = D_Charlie( sheenRoughness, dotNH );
	float V = V_Neubelt( dotNV, dotNL );
	return sheenColor * ( D * V );
}
#endif
float IBLSheenBRDF( const in vec3 normal, const in vec3 viewDir, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	float r2 = roughness * roughness;
	float rInv = 1.0 / ( roughness + 0.1 );
	float a = -1.9362 + 1.0678 * roughness + 0.4573 * r2 - 0.8469 * rInv;
	float b = -0.6014 + 0.5538 * roughness - 0.4670 * r2 - 0.1255 * rInv;
	float DG = exp( a * dotNV + b );
	return saturate( DG );
}
vec3 EnvironmentBRDF( const in vec3 normal, const in vec3 viewDir, const in vec3 specularColor, const in float specularF90, const in float roughness ) {
	float dotNV = saturate( dot( normal, viewDir ) );
	vec2 fab = texture2D( dfgLUT, vec2( roughness, dotNV ) ).rg;
	return specularColor * fab.x + specularF90 * fab.y;
}
#ifdef USE_IRIDESCENCE
void computeMultiscatteringIridescence( const in vec2 fab, const in vec3 specularColor, const in float specularF90, const in float iridescence, const in vec3 iridescenceF0, inout vec3 singleScatter, inout vec3 multiScatter ) {
#else
void computeMultiscattering( const in vec2 fab, const in vec3 specularColor, const in float specularF90, inout vec3 singleScatter, inout vec3 multiScatter ) {
#endif
	#ifdef USE_IRIDESCENCE
		vec3 Fr = mix( specularColor, iridescenceF0, iridescence );
	#else
		vec3 Fr = specularColor;
	#endif
	vec3 FssEss = Fr * fab.x + specularF90 * fab.y;
	float Ess = fab.x + fab.y;
	float Ems = 1.0 - Ess;
	vec3 Favg = Fr + ( 1.0 - Fr ) * 0.047619;	vec3 Fms = FssEss * Favg / ( 1.0 - Ems * Favg );
	singleScatter += FssEss;
	multiScatter += Fms * Ems;
}
#if NUM_RECT_AREA_LIGHTS > 0
	void RE_Direct_RectArea_Physical( const in RectAreaLight rectAreaLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
		vec3 normal = geometryNormal;
		vec3 viewDir = geometryViewDir;
		vec3 position = geometryPosition;
		vec3 lightPos = rectAreaLight.position;
		vec3 halfWidth = rectAreaLight.halfWidth;
		vec3 halfHeight = rectAreaLight.halfHeight;
		vec3 lightColor = rectAreaLight.color;
		float roughness = material.roughness;
		vec3 rectCoords[ 4 ];
		rectCoords[ 0 ] = lightPos + halfWidth - halfHeight;		rectCoords[ 1 ] = lightPos - halfWidth - halfHeight;
		rectCoords[ 2 ] = lightPos - halfWidth + halfHeight;
		rectCoords[ 3 ] = lightPos + halfWidth + halfHeight;
		vec2 uv = LTC_Uv( normal, viewDir, roughness );
		vec4 t1 = texture2D( ltc_1, uv );
		vec4 t2 = texture2D( ltc_2, uv );
		mat3 mInv = mat3(
			vec3( t1.x, 0, t1.y ),
			vec3(    0, 1,    0 ),
			vec3( t1.z, 0, t1.w )
		);
		vec3 fresnel = ( material.specularColorBlended * t2.x + ( material.specularF90 - material.specularColorBlended ) * t2.y );
		reflectedLight.directSpecular += lightColor * fresnel * LTC_Evaluate( normal, viewDir, position, mInv, rectCoords );
		reflectedLight.directDiffuse += lightColor * material.diffuseContribution * LTC_Evaluate( normal, viewDir, position, mat3( 1.0 ), rectCoords );
		#ifdef USE_CLEARCOAT
			vec3 Ncc = geometryClearcoatNormal;
			vec2 uvClearcoat = LTC_Uv( Ncc, viewDir, material.clearcoatRoughness );
			vec4 t1Clearcoat = texture2D( ltc_1, uvClearcoat );
			vec4 t2Clearcoat = texture2D( ltc_2, uvClearcoat );
			mat3 mInvClearcoat = mat3(
				vec3( t1Clearcoat.x, 0, t1Clearcoat.y ),
				vec3(             0, 1,             0 ),
				vec3( t1Clearcoat.z, 0, t1Clearcoat.w )
			);
			vec3 fresnelClearcoat = material.clearcoatF0 * t2Clearcoat.x + ( material.clearcoatF90 - material.clearcoatF0 ) * t2Clearcoat.y;
			clearcoatSpecularDirect += lightColor * fresnelClearcoat * LTC_Evaluate( Ncc, viewDir, position, mInvClearcoat, rectCoords );
		#endif
	}
#endif
void RE_Direct_Physical( const in IncidentLight directLight, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	float dotNL = saturate( dot( geometryNormal, directLight.direction ) );
	vec3 irradiance = dotNL * directLight.color;
	#ifdef USE_CLEARCOAT
		float dotNLcc = saturate( dot( geometryClearcoatNormal, directLight.direction ) );
		vec3 ccIrradiance = dotNLcc * directLight.color;
		clearcoatSpecularDirect += ccIrradiance * BRDF_GGX_Clearcoat( directLight.direction, geometryViewDir, geometryClearcoatNormal, material );
	#endif
	#ifdef USE_SHEEN
 
 		sheenSpecularDirect += irradiance * BRDF_Sheen( directLight.direction, geometryViewDir, geometryNormal, material.sheenColor, material.sheenRoughness );
 
 		float sheenAlbedoV = IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness );
 		float sheenAlbedoL = IBLSheenBRDF( geometryNormal, directLight.direction, material.sheenRoughness );
 
 		float sheenEnergyComp = 1.0 - max3( material.sheenColor ) * max( sheenAlbedoV, sheenAlbedoL );
 
 		irradiance *= sheenEnergyComp;
 
 	#endif
	vec3 specularBRDF = BRDF_GGX( directLight.direction, geometryViewDir, geometryNormal, material );
	#ifdef USE_RETROREFLECTION
		vec3 retroViewDir = reflect( - geometryViewDir, geometryNormal );
		vec3 retroSpecularBRDF = BRDF_GGX( directLight.direction, retroViewDir, geometryNormal, material );
		specularBRDF = mix( specularBRDF, retroSpecularBRDF, saturate( material.retroreflectivity ) );
	#endif
	reflectedLight.directSpecular += irradiance * specularBRDF * material.multiScatteringCompensation;
	vec3 halfDir = normalize( directLight.direction + geometryViewDir );
	float dotVH = saturate( dot( geometryViewDir, halfDir ) );
	vec3 F = F_Schlick( material.specularColor, material.specularF90, dotVH );
	#ifdef USE_RETROREFLECTION
		vec3 retroHalfDir = normalize( directLight.direction + retroViewDir );
		float dotRetroVH = saturate( dot( retroViewDir, retroHalfDir ) );
		vec3 retroF = F_Schlick( material.specularColor, material.specularF90, dotRetroVH );
		F = mix( F, retroF, saturate( material.retroreflectivity ) );
	#endif
	#ifdef USE_DIFFUSE_ROUGHNESS
		vec3 diffuseBRDF = BRDF_EON( directLight.direction, geometryViewDir, geometryNormal, material.diffuseColor, material.diffuseRoughness ) * ( 1.0 - material.metalness );
	#else
		vec3 diffuseBRDF = BRDF_Lambert( material.diffuseContribution );
	#endif
	reflectedLight.directDiffuse += irradiance * diffuseBRDF * ( 1.0 - F );
}
void RE_IndirectDiffuse_Physical( const in vec3 irradiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight ) {
	vec3 singleScattering = vec3( 0.0 );
	vec3 multiScattering = vec3( 0.0 );
	#ifdef USE_IRIDESCENCE
		computeMultiscatteringIridescence( material.dfg, material.specularColor, material.specularF90, material.iridescence, material.iridescenceF0Dielectric, singleScattering, multiScattering );
	#else
		computeMultiscattering( material.dfg, material.specularColor, material.specularF90, singleScattering, multiScattering );
	#endif
	#ifdef USE_DIFFUSE_ROUGHNESS
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		vec3 diffuseAlbedo = EON_DirectionalAlbedo( material.diffuseColor, material.diffuseRoughness, dotNV ) * ( 1.0 - material.metalness );
		vec3 diffuse = irradiance * RECIPROCAL_PI * diffuseAlbedo * ( 1.0 - singleScattering - multiScattering );
	#else
		vec3 diffuse = irradiance * BRDF_Lambert( material.diffuseContribution ) * ( 1.0 - singleScattering - multiScattering );
	#endif
	#ifdef USE_SHEEN
		float sheenAlbedo = IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness );
		sheenSpecularIndirect += irradiance * material.sheenColor * sheenAlbedo * RECIPROCAL_PI;
		float sheenEnergyComp = 1.0 - max3( material.sheenColor ) * sheenAlbedo;
		diffuse *= sheenEnergyComp;
	#endif
	reflectedLight.indirectDiffuse += diffuse;
}
void RE_IndirectSpecular_Physical( const in vec3 radiance, const in vec3 irradiance, const in vec3 clearcoatRadiance, const in vec3 geometryPosition, const in vec3 geometryNormal, const in vec3 geometryViewDir, const in vec3 geometryClearcoatNormal, const in PhysicalMaterial material, inout ReflectedLight reflectedLight) {
	#ifdef USE_CLEARCOAT
		clearcoatSpecularIndirect += clearcoatRadiance * EnvironmentBRDF( geometryClearcoatNormal, geometryViewDir, material.clearcoatF0, material.clearcoatF90, material.clearcoatRoughness );
	#endif
	#ifdef USE_SHEEN
		sheenSpecularIndirect += irradiance * material.sheenColor * IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness ) * RECIPROCAL_PI;
 	#endif
	vec3 singleScatteringDielectric = vec3( 0.0 );
	vec3 multiScatteringDielectric = vec3( 0.0 );
	vec3 singleScatteringMetallic = vec3( 0.0 );
	vec3 multiScatteringMetallic = vec3( 0.0 );
	#ifdef USE_IRIDESCENCE
		computeMultiscatteringIridescence( material.dfg, material.specularColor, material.specularF90, material.iridescence, material.iridescenceF0Dielectric, singleScatteringDielectric, multiScatteringDielectric );
		computeMultiscatteringIridescence( material.dfg, material.diffuseColor, material.specularF90, material.iridescence, material.iridescenceF0Metallic, singleScatteringMetallic, multiScatteringMetallic );
	#else
		computeMultiscattering( material.dfg, material.specularColor, material.specularF90, singleScatteringDielectric, multiScatteringDielectric );
		computeMultiscattering( material.dfg, material.diffuseColor, material.specularF90, singleScatteringMetallic, multiScatteringMetallic );
	#endif
	vec3 singleScattering = mix( singleScatteringDielectric, singleScatteringMetallic, material.metalness );
	vec3 multiScattering = mix( multiScatteringDielectric, multiScatteringMetallic, material.metalness );
	vec3 totalScatteringDielectric = singleScatteringDielectric + multiScatteringDielectric;
	#ifdef USE_DIFFUSE_ROUGHNESS
		float dotNV = saturate( dot( geometryNormal, geometryViewDir ) );
		vec3 diffuse = EON_DirectionalAlbedo( material.diffuseColor, material.diffuseRoughness, dotNV ) * ( 1.0 - material.metalness ) * ( 1.0 - totalScatteringDielectric );
	#else
		vec3 diffuse = material.diffuseContribution * ( 1.0 - totalScatteringDielectric );
	#endif
	vec3 cosineWeightedIrradiance = irradiance * RECIPROCAL_PI;
	vec3 indirectSpecular = radiance * singleScattering;
	indirectSpecular += multiScattering * cosineWeightedIrradiance;
	vec3 indirectDiffuse = diffuse * cosineWeightedIrradiance;
	#ifdef USE_SHEEN
		float sheenAlbedo = IBLSheenBRDF( geometryNormal, geometryViewDir, material.sheenRoughness );
		float sheenEnergyComp = 1.0 - max3( material.sheenColor ) * sheenAlbedo;
		indirectSpecular *= sheenEnergyComp;
		indirectDiffuse *= sheenEnergyComp;
	#endif
	reflectedLight.indirectSpecular += indirectSpecular;
	reflectedLight.indirectDiffuse += indirectDiffuse;
}
#define RE_Direct				RE_Direct_Physical
#define RE_Direct_RectArea		RE_Direct_RectArea_Physical
#define RE_IndirectDiffuse		RE_IndirectDiffuse_Physical
#define RE_IndirectSpecular		RE_IndirectSpecular_Physical
float computeSpecularOcclusion( const in float dotNV, const in float ambientOcclusion, const in float roughness ) {
	return saturate( pow( dotNV + ambientOcclusion, exp2( - 16.0 * roughness - 1.0 ) ) - 1.0 + ambientOcclusion );
}`,lights_fragment_begin:`
vec3 geometryPosition = - vViewPosition;
vec3 geometryNormal = normal;
vec3 geometryViewDir = ( isOrthographic ) ? vec3( 0, 0, 1 ) : normalize( vViewPosition );
vec3 geometryClearcoatNormal = vec3( 0.0 );
#ifdef USE_CLEARCOAT
	geometryClearcoatNormal = clearcoatNormal;
#endif
#ifdef USE_IRIDESCENCE
	float dotNVi = saturate( dot( normal, geometryViewDir ) );
	if ( material.iridescenceThickness == 0.0 ) {
		material.iridescence = 0.0;
	} else {
		material.iridescence = saturate( material.iridescence );
	}
	if ( material.iridescence > 0.0 ) {
		vec3 iridescenceFresnelDielectric = evalIridescence( 1.0, material.iridescenceIOR, dotNVi, material.iridescenceThickness, material.specularColor );
		vec3 iridescenceFresnelMetallic = evalIridescence( 1.0, material.iridescenceIOR, dotNVi, material.iridescenceThickness, material.diffuseColor );
		material.iridescenceFresnel = mix( iridescenceFresnelDielectric, iridescenceFresnelMetallic, material.metalness );
		material.iridescenceF0Dielectric = Schlick_to_F0( iridescenceFresnelDielectric, 1.0, dotNVi );
		material.iridescenceF0Metallic = Schlick_to_F0( iridescenceFresnelMetallic, 1.0, dotNVi );
	}
#endif
#ifdef STANDARD
	float dotNVms = saturate( dot( geometryNormal, geometryViewDir ) );
	material.dfg = texture2D( dfgLUT, vec2( material.roughness, dotNVms ) ).rg;
	#if ( NUM_SUN_LIGHTS > 0 || NUM_DIR_LIGHTS > 0 || NUM_POINT_LIGHTS > 0 || NUM_SPOT_LIGHTS > 0 )
		float EssMs = material.dfg.x + material.dfg.y;
		material.multiScatteringCompensation = 1.0 + material.specularColorBlended * ( 1.0 / EssMs - 1.0 );
	#endif
#endif
IncidentLight directLight;
#if ( NUM_POINT_LIGHTS > 0 ) && defined( RE_Direct )
	PointLight pointLight;
	#if defined( USE_SHADOWMAP ) && NUM_POINT_LIGHT_SHADOWS > 0
	PointLightShadow pointLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHTS; i ++ ) {
		pointLight = pointLights[ i ];
		getPointLightInfo( pointLight, geometryPosition, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_POINT_LIGHT_SHADOWS ) && ( defined( SHADOWMAP_TYPE_PCF ) || defined( SHADOWMAP_TYPE_BASIC ) )
		pointLightShadow = pointLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getPointShadow( pointShadowMap[ i ], pointLightShadow.shadowMapSize, pointLightShadow.shadowIntensity, pointLightShadow.shadowBias, pointLightShadow.shadowRadius, vPointShadowCoord[ i ], pointLightShadow.shadowCameraNear, pointLightShadow.shadowCameraFar ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_SPOT_LIGHTS > 0 ) && defined( RE_Direct )
	SpotLight spotLight;
	vec4 spotColor;
	vec3 spotLightCoord;
	bool inSpotLightMap;
	#if defined( USE_SHADOWMAP ) && NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHTS; i ++ ) {
		spotLight = spotLights[ i ];
		getSpotLightInfo( spotLight, geometryPosition, directLight );
		#if ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#define SPOT_LIGHT_MAP_INDEX UNROLLED_LOOP_INDEX
		#elif ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		#define SPOT_LIGHT_MAP_INDEX NUM_SPOT_LIGHT_MAPS
		#else
		#define SPOT_LIGHT_MAP_INDEX ( UNROLLED_LOOP_INDEX - NUM_SPOT_LIGHT_SHADOWS + NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS )
		#endif
		#if ( SPOT_LIGHT_MAP_INDEX < NUM_SPOT_LIGHT_MAPS )
			spotLightCoord = vSpotLightCoord[ i ].xyz / vSpotLightCoord[ i ].w;
			inSpotLightMap = all( lessThan( abs( spotLightCoord * 2. - 1. ), vec3( 1.0 ) ) );
			spotColor = texture2D( spotLightMap[ SPOT_LIGHT_MAP_INDEX ], spotLightCoord.xy );
			directLight.color = inSpotLightMap ? directLight.color * spotColor.rgb : directLight.color;
		#endif
		#undef SPOT_LIGHT_MAP_INDEX
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
		spotLightShadow = spotLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( spotShadowMap[ i ], spotLightShadow.shadowMapSize, spotLightShadow.shadowIntensity, spotLightShadow.shadowBias, spotLightShadow.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_SUN_LIGHTS > 0 ) && defined( RE_Direct )
	SunLight sunLight;
	#if defined( USE_SHADOWMAP ) && NUM_SUN_LIGHT_SHADOWS > 0
	SunLightShadow sunLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SUN_LIGHTS; i ++ ) {
		sunLight = sunLights[ i ];
		getSunLightInfo( sunLight, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_SUN_LIGHT_SHADOWS )
		sunLightShadow = sunLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getSunShadow( sunShadowMap[ i ], sunLightShadow, UNROLLED_LOOP_INDEX ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_DIR_LIGHTS > 0 ) && defined( RE_Direct )
	DirectionalLight directionalLight;
	#if defined( USE_SHADOWMAP ) && NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLightShadow;
	#endif
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHTS; i ++ ) {
		directionalLight = directionalLights[ i ];
		getDirectionalLightInfo( directionalLight, directLight );
		#if defined( USE_SHADOWMAP ) && ( UNROLLED_LOOP_INDEX < NUM_DIR_LIGHT_SHADOWS )
		directionalLightShadow = directionalLightShadows[ i ];
		directLight.color *= ( directLight.visible && receiveShadow ) ? getShadow( directionalShadowMap[ i ], directionalLightShadow.shadowMapSize, directionalLightShadow.shadowIntensity, directionalLightShadow.shadowBias, directionalLightShadow.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
		#endif
		RE_Direct( directLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if ( NUM_RECT_AREA_LIGHTS > 0 ) && defined( RE_Direct_RectArea )
	RectAreaLight rectAreaLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_RECT_AREA_LIGHTS; i ++ ) {
		rectAreaLight = rectAreaLights[ i ];
		RE_Direct_RectArea( rectAreaLight, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
	}
	#pragma unroll_loop_end
#endif
#if defined( RE_IndirectDiffuse )
	vec3 iblIrradiance = vec3( 0.0 );
	vec3 irradiance = getAmbientLightIrradiance( ambientLightColor );
	#if defined( USE_LIGHT_PROBES )
		irradiance += getLightProbeIrradiance( lightProbe, geometryNormal );
	#endif
	#if ( NUM_HEMI_LIGHTS > 0 )
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_HEMI_LIGHTS; i ++ ) {
			irradiance += getHemisphereLightIrradiance( hemisphereLights[ i ], geometryNormal );
		}
		#pragma unroll_loop_end
	#endif
	#if NUM_LIGHT_PROBE_GRIDS > 0
		vec3 probeWorldPos = ( ( vec4( geometryPosition, 1.0 ) - viewMatrix[ 3 ] ) * viewMatrix ).xyz;
		vec3 probeWorldNormal = transformNormalByInverseViewMatrix( geometryNormal, viewMatrix );
		int probeGrid = - 1;
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_LIGHT_PROBE_GRIDS; i ++ ) {
			if ( isInsideLightProbeGrid( probeWorldPos, probeWorldNormal, probesMin[ i ], probesMax[ i ], probesResolution[ i ] ) ) probeGrid = UNROLLED_LOOP_INDEX;
		}
		#pragma unroll_loop_end
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_LIGHT_PROBE_GRIDS; i ++ ) {
			if ( probeGrid == UNROLLED_LOOP_INDEX ) irradiance += getLightProbeGridIrradiance( probesSH[ i ], probesMin[ i ], probesMax[ i ], probesResolution[ i ], probeWorldPos, probeWorldNormal );
		}
		#pragma unroll_loop_end
	#endif
#endif
#if defined( RE_IndirectSpecular )
	vec3 radiance = vec3( 0.0 );
	vec3 clearcoatRadiance = vec3( 0.0 );
#endif`,lights_fragment_maps:`#if defined( RE_IndirectDiffuse )
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		vec3 lightMapIrradiance = lightMapTexel.rgb * lightMapIntensity;
		irradiance += lightMapIrradiance;
	#endif
	#if defined( USE_ENVMAP ) && defined( ENVMAP_TYPE_PMREM )
		#if defined( STANDARD ) || defined( LAMBERT ) || defined( PHONG )
			iblIrradiance += getIBLIrradiance( geometryNormal );
		#endif
	#endif
#endif
#if defined( USE_ENVMAP ) && defined( RE_IndirectSpecular )
	#ifdef USE_ANISOTROPY
		vec3 iblRadiance = getIBLAnisotropyRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
	#else
		vec3 iblRadiance = getIBLRadiance( geometryViewDir, geometryNormal, material.roughness );
	#endif
	#ifdef USE_RETROREFLECTION
		#ifdef USE_ANISOTROPY
			vec3 retroIBLRadiance = getIBLAnisotropyRetroRadiance( geometryViewDir, geometryNormal, material.roughness, material.anisotropyB, material.anisotropy );
		#else
			vec3 retroIBLRadiance = getIBLRetroRadiance( geometryViewDir, geometryNormal, material.roughness );
		#endif
		iblRadiance = mix( iblRadiance, retroIBLRadiance, saturate( material.retroreflectivity ) );
	#endif
	radiance += iblRadiance;
	#ifdef USE_CLEARCOAT
		clearcoatRadiance += getIBLRadiance( geometryViewDir, geometryClearcoatNormal, material.clearcoatRoughness );
	#endif
#endif`,lights_fragment_end:`#if defined( RE_IndirectDiffuse )
	#if defined( LAMBERT ) || defined( PHONG )
		irradiance += iblIrradiance;
	#endif
	RE_IndirectDiffuse( irradiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif
#if defined( RE_IndirectSpecular )
	RE_IndirectSpecular( radiance, iblIrradiance, clearcoatRadiance, geometryPosition, geometryNormal, geometryViewDir, geometryClearcoatNormal, material, reflectedLight );
#endif`,lightprobes_pars_fragment:`#if NUM_LIGHT_PROBE_GRIDS > 0
uniform highp sampler3D probesSH[ NUM_LIGHT_PROBE_GRIDS ];
uniform vec3 probesMin[ NUM_LIGHT_PROBE_GRIDS ];
uniform vec3 probesMax[ NUM_LIGHT_PROBE_GRIDS ];
uniform vec3 probesResolution[ NUM_LIGHT_PROBE_GRIDS ];
bool isInsideLightProbeGrid( vec3 worldPos, vec3 worldNormal, vec3 probesMin, vec3 probesMax, vec3 probesResolution ) {
	vec3 spacing = ( probesMax - probesMin ) / probesResolution;
	vec3 samplePos = worldPos + worldNormal * spacing * 0.5;
	vec3 margin = spacing * 0.01;
	return all( greaterThanEqual( samplePos, probesMin - margin ) ) && all( lessThanEqual( samplePos, probesMax + margin ) );
}
vec3 getLightProbeGridIrradiance( highp sampler3D probesSH, vec3 probesMin, vec3 probesMax, vec3 probesResolution, vec3 worldPos, vec3 worldNormal ) {
	vec3 res = probesResolution;
	vec3 gridRange = probesMax - probesMin;
	vec3 probeSpacing = gridRange / res;
	vec3 samplePos = worldPos + worldNormal * probeSpacing * 0.5;
	vec3 uvw = clamp( ( samplePos - probesMin ) / gridRange, 0.5 / res, 1.0 - 0.5 / res );
	float nz          = res.z;
	float paddedSlices = nz + 2.0;
	float atlasDepth  = 7.0 * paddedSlices;
	float uvZBase     = uvw.z * nz + 1.0;
	vec4 s0 = texture( probesSH, vec3( uvw.xy, ( uvZBase                       ) / atlasDepth ) );
	vec4 s1 = texture( probesSH, vec3( uvw.xy, ( uvZBase +       paddedSlices   ) / atlasDepth ) );
	vec4 s2 = texture( probesSH, vec3( uvw.xy, ( uvZBase + 2.0 * paddedSlices   ) / atlasDepth ) );
	vec4 s3 = texture( probesSH, vec3( uvw.xy, ( uvZBase + 3.0 * paddedSlices   ) / atlasDepth ) );
	vec4 s4 = texture( probesSH, vec3( uvw.xy, ( uvZBase + 4.0 * paddedSlices   ) / atlasDepth ) );
	vec4 s5 = texture( probesSH, vec3( uvw.xy, ( uvZBase + 5.0 * paddedSlices   ) / atlasDepth ) );
	vec4 s6 = texture( probesSH, vec3( uvw.xy, ( uvZBase + 6.0 * paddedSlices   ) / atlasDepth ) );
	vec3 c0 = s0.xyz;
	vec3 c1 = vec3( s0.w, s1.xy );
	vec3 c2 = vec3( s1.zw, s2.x );
	vec3 c3 = s2.yzw;
	vec3 c4 = s3.xyz;
	vec3 c5 = vec3( s3.w, s4.xy );
	vec3 c6 = vec3( s4.zw, s5.x );
	vec3 c7 = s5.yzw;
	vec3 c8 = s6.xyz;
	float x = worldNormal.x, y = worldNormal.y, z = worldNormal.z;
	vec3 result = c0 * 0.886227;
	result += c1 * 2.0 * 0.511664 * y;
	result += c2 * 2.0 * 0.511664 * z;
	result += c3 * 2.0 * 0.511664 * x;
	result += c4 * 2.0 * 0.429043 * x * y;
	result += c5 * 2.0 * 0.429043 * y * z;
	result += c6 * ( 0.743125 * z * z - 0.247708 );
	result += c7 * 2.0 * 0.429043 * x * z;
	result += c8 * 0.429043 * ( x * x - y * y );
	return max( result, vec3( 0.0 ) );
}
#endif`,logdepthbuf_fragment:`#if defined( USE_LOGARITHMIC_DEPTH_BUFFER )
	gl_FragDepth = vIsPerspective == 0.0 ? gl_FragCoord.z : log2( vFragDepth ) * logDepthBufFC * 0.5;
#endif`,logdepthbuf_pars_fragment:`#if defined( USE_LOGARITHMIC_DEPTH_BUFFER )
	uniform float logDepthBufFC;
	varying float vFragDepth;
	varying float vIsPerspective;
#endif`,logdepthbuf_pars_vertex:`#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
	varying float vFragDepth;
	varying float vIsPerspective;
#endif`,logdepthbuf_vertex:`#ifdef USE_LOGARITHMIC_DEPTH_BUFFER
	vFragDepth = 1.0 + gl_Position.w;
	vIsPerspective = float( isPerspectiveMatrix( projectionMatrix ) );
#endif`,map_fragment:`#ifdef USE_MAP
	vec4 sampledDiffuseColor = texture2D( map, vMapUv );
	#ifdef DECODE_VIDEO_TEXTURE
		sampledDiffuseColor = sRGBTransferEOTF( sampledDiffuseColor );
	#endif
	diffuseColor *= sampledDiffuseColor;
#endif`,map_pars_fragment:`#ifdef USE_MAP
	uniform sampler2D map;
#endif`,map_particle_fragment:`#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
	#if defined( USE_POINTS_UV )
		vec2 uv = vUv;
	#else
		vec2 uv = ( uvTransform * vec3( gl_PointCoord.x, 1.0 - gl_PointCoord.y, 1 ) ).xy;
	#endif
#endif
#ifdef USE_MAP
	diffuseColor *= texture2D( map, uv );
#endif
#ifdef USE_ALPHAMAP
	diffuseColor.a *= texture2D( alphaMap, uv ).g;
#endif`,map_particle_pars_fragment:`#if defined( USE_POINTS_UV )
	varying vec2 vUv;
#else
	#if defined( USE_MAP ) || defined( USE_ALPHAMAP )
		uniform mat3 uvTransform;
	#endif
#endif
#ifdef USE_MAP
	uniform sampler2D map;
#endif
#ifdef USE_ALPHAMAP
	uniform sampler2D alphaMap;
#endif`,metalnessmap_fragment:`float metalnessFactor = metalness;
#ifdef USE_METALNESSMAP
	vec4 texelMetalness = texture2D( metalnessMap, vMetalnessMapUv );
	metalnessFactor *= texelMetalness.b;
#endif`,metalnessmap_pars_fragment:`#ifdef USE_METALNESSMAP
	uniform sampler2D metalnessMap;
#endif`,morphinstance_vertex:`#ifdef USE_INSTANCING_MORPH
	float morphTargetInfluences[ MORPHTARGETS_COUNT ];
	float morphTargetBaseInfluence = texelFetch( morphTexture, ivec2( 0, gl_InstanceID ), 0 ).r;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		morphTargetInfluences[i] =  texelFetch( morphTexture, ivec2( i + 1, gl_InstanceID ), 0 ).r;
	}
#endif`,morphcolor_vertex:`#if defined( USE_MORPHCOLORS )
	#if defined( USE_COLOR_ALPHA )
		vColor *= morphTargetBaseInfluence;
	#elif defined( USE_COLOR )
		vColor.rgb *= morphTargetBaseInfluence;
	#endif
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		#if defined( USE_COLOR_ALPHA )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor += getMorph( gl_VertexID, i, 2 ) * morphTargetInfluences[ i ];
		#elif defined( USE_COLOR )
			if ( morphTargetInfluences[ i ] != 0.0 ) vColor.rgb += getMorph( gl_VertexID, i, 2 ).rgb * morphTargetInfluences[ i ];
		#endif
	}
#endif`,morphnormal_vertex:`#ifdef USE_MORPHNORMALS
	objectNormal *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		if ( morphTargetInfluences[ i ] != 0.0 ) objectNormal += getMorph( gl_VertexID, i, 1 ).xyz * morphTargetInfluences[ i ];
	}
#endif`,morphtarget_pars_vertex:`#ifdef USE_MORPHTARGETS
	#ifndef USE_INSTANCING_MORPH
		uniform float morphTargetBaseInfluence;
		uniform float morphTargetInfluences[ MORPHTARGETS_COUNT ];
	#endif
	uniform sampler2DArray morphTargetsTexture;
	uniform ivec2 morphTargetsTextureSize;
	vec4 getMorph( const in int vertexIndex, const in int morphTargetIndex, const in int offset ) {
		int texelIndex = vertexIndex * MORPHTARGETS_TEXTURE_STRIDE + offset;
		int y = texelIndex / morphTargetsTextureSize.x;
		int x = texelIndex - y * morphTargetsTextureSize.x;
		ivec3 morphUV = ivec3( x, y, morphTargetIndex );
		return texelFetch( morphTargetsTexture, morphUV, 0 );
	}
#endif`,morphtarget_vertex:`#ifdef USE_MORPHTARGETS
	transformed *= morphTargetBaseInfluence;
	for ( int i = 0; i < MORPHTARGETS_COUNT; i ++ ) {
		if ( morphTargetInfluences[ i ] != 0.0 ) transformed += getMorph( gl_VertexID, i, 0 ).xyz * morphTargetInfluences[ i ];
	}
#endif`,normal_fragment_begin:`float faceDirection = gl_FrontFacing ? 1.0 : - 1.0;
#ifdef FLAT_SHADED
	vec3 fdx = dFdx( vViewPosition );
	vec3 fdy = dFdy( vViewPosition );
	vec3 normal = normalize( cross( fdx, fdy ) );
#else
	vec3 normal = normalize( vNormal );
	#ifdef DOUBLE_SIDED
		normal *= faceDirection;
	#endif
#endif
#if defined( USE_NORMALMAP_TANGENTSPACE ) || defined( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY )
	#ifdef USE_TANGENT
		mat3 tbn = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn = getTangentFrame( - vViewPosition, normal,
		#if defined( USE_NORMALMAP )
			vNormalMapUv
		#elif defined( USE_CLEARCOAT_NORMALMAP )
			vClearcoatNormalMapUv
		#else
			vUv
		#endif
		);
	#endif
	#ifdef DOUBLE_SIDED
		tbn[0] *= faceDirection;
		tbn[1] *= faceDirection;
	#endif
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	#ifdef USE_TANGENT
		mat3 tbn2 = mat3( normalize( vTangent ), normalize( vBitangent ), normal );
	#else
		mat3 tbn2 = getTangentFrame( - vViewPosition, normal, vClearcoatNormalMapUv );
	#endif
	#ifdef DOUBLE_SIDED
		tbn2[0] *= faceDirection;
		tbn2[1] *= faceDirection;
	#endif
#endif
vec3 nonPerturbedNormal = normal;`,normal_fragment_maps:`#ifdef USE_NORMALMAP_OBJECTSPACE
	normal = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	#ifdef FLIP_SIDED
		normal = - normal;
	#endif
	#ifdef DOUBLE_SIDED
		normal = normal * faceDirection;
	#endif
	normal = normalize( normalMatrix * normal );
#elif defined( USE_NORMALMAP_TANGENTSPACE )
	vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
	#if defined( USE_PACKED_NORMALMAP )
		mapN = vec3( mapN.xy, sqrt( saturate( 1.0 - dot( mapN.xy, mapN.xy ) ) ) );
	#endif
	mapN.xy *= normalScale;
	normal = normalize( tbn * mapN );
#elif defined( USE_BUMPMAP )
	normal = perturbNormalArb( - vViewPosition, normal, dHdxy_fwd(), faceDirection );
#endif`,normal_pars_fragment:`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,normal_pars_vertex:`#ifndef FLAT_SHADED
	varying vec3 vNormal;
	#ifdef USE_TANGENT
		varying vec3 vTangent;
		varying vec3 vBitangent;
	#endif
#endif`,normal_vertex:`#ifndef FLAT_SHADED
	vNormal = normalize( transformedNormal );
	#ifdef USE_TANGENT
		vTangent = normalize( transformedTangent );
		vBitangent = normalize( cross( vNormal, vTangent ) * tangent.w );
		#ifdef FLIP_SIDED
			vBitangent = - vBitangent;
		#endif
	#endif
#endif`,normalmap_pars_fragment:`#ifdef USE_NORMALMAP
	uniform sampler2D normalMap;
	uniform vec2 normalScale;
#endif
#ifdef USE_NORMALMAP_OBJECTSPACE
	uniform mat3 normalMatrix;
#endif
#if ! defined ( USE_TANGENT ) && ( defined ( USE_NORMALMAP_TANGENTSPACE ) || defined ( USE_CLEARCOAT_NORMALMAP ) || defined( USE_ANISOTROPY ) )
	mat3 getTangentFrame( vec3 eye_pos, vec3 surf_norm, vec2 uv ) {
		vec3 q0 = dFdx( eye_pos.xyz );
		vec3 q1 = dFdy( eye_pos.xyz );
		vec2 st0 = dFdx( uv.st );
		vec2 st1 = dFdy( uv.st );
		vec3 N = surf_norm;
		vec3 q1perp = cross( q1, N );
		vec3 q0perp = cross( N, q0 );
		vec3 T = q1perp * st0.x + q0perp * st1.x;
		vec3 B = q1perp * st0.y + q0perp * st1.y;
		float det = max( dot( T, T ), dot( B, B ) );
		float scale = ( det == 0.0 ) ? 0.0 : inversesqrt( det );
		return mat3( T * scale, B * scale, N );
	}
#endif`,clearcoat_normal_fragment_begin:`#ifdef USE_CLEARCOAT
	vec3 clearcoatNormal = nonPerturbedNormal;
#endif`,clearcoat_normal_fragment_maps:`#ifdef USE_CLEARCOAT_NORMALMAP
	vec3 clearcoatMapN = texture2D( clearcoatNormalMap, vClearcoatNormalMapUv ).xyz * 2.0 - 1.0;
	clearcoatMapN.xy *= clearcoatNormalScale;
	clearcoatNormal = normalize( tbn2 * clearcoatMapN );
#endif`,clearcoat_pars_fragment:`#ifdef USE_CLEARCOATMAP
	uniform sampler2D clearcoatMap;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform sampler2D clearcoatNormalMap;
	uniform vec2 clearcoatNormalScale;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform sampler2D clearcoatRoughnessMap;
#endif`,iridescence_pars_fragment:`#ifdef USE_IRIDESCENCEMAP
	uniform sampler2D iridescenceMap;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform sampler2D iridescenceThicknessMap;
#endif`,opaque_fragment:`#ifdef OPAQUE
diffuseColor.a = 1.0;
#endif
#ifdef USE_TRANSMISSION
diffuseColor.a *= material.transmissionAlpha;
#endif
gl_FragColor = vec4( outgoingLight, diffuseColor.a );`,packing:`vec3 packNormalToRGB( const in vec3 normal ) {
	return normalize( normal ) * 0.5 + 0.5;
}
vec3 unpackRGBToNormal( const in vec3 rgb ) {
	return 2.0 * rgb.xyz - 1.0;
}
const float PackUpscale = 256. / 255.;const float UnpackDownscale = 255. / 256.;const float ShiftRight8 = 1. / 256.;
const float Inv255 = 1. / 255.;
const vec4 PackFactors = vec4( 1.0, 256.0, 256.0 * 256.0, 256.0 * 256.0 * 256.0 );
const vec2 UnpackFactors2 = vec2( UnpackDownscale, 1.0 / PackFactors.g );
const vec3 UnpackFactors3 = vec3( UnpackDownscale / PackFactors.rg, 1.0 / PackFactors.b );
const vec4 UnpackFactors4 = vec4( UnpackDownscale / PackFactors.rgb, 1.0 / PackFactors.a );
vec4 packDepthToRGBA( const in float v ) {
	if( v <= 0.0 )
		return vec4( 0., 0., 0., 0. );
	if( v >= 1.0 )
		return vec4( 1., 1., 1., 1. );
	float vuf;
	float af = modf( v * PackFactors.a, vuf );
	float bf = modf( vuf * ShiftRight8, vuf );
	float gf = modf( vuf * ShiftRight8, vuf );
	return vec4( vuf * Inv255, gf * PackUpscale, bf * PackUpscale, af );
}
vec3 packDepthToRGB( const in float v ) {
	if( v <= 0.0 )
		return vec3( 0., 0., 0. );
	if( v >= 1.0 )
		return vec3( 1., 1., 1. );
	float vuf;
	float bf = modf( v * PackFactors.b, vuf );
	float gf = modf( vuf * ShiftRight8, vuf );
	return vec3( vuf * Inv255, gf * PackUpscale, bf );
}
vec2 packDepthToRG( const in float v ) {
	if( v <= 0.0 )
		return vec2( 0., 0. );
	if( v >= 1.0 )
		return vec2( 1., 1. );
	float vuf;
	float gf = modf( v * 256., vuf );
	return vec2( vuf * Inv255, gf );
}
float unpackRGBAToDepth( const in vec4 v ) {
	return dot( v, UnpackFactors4 );
}
float unpackRGBToDepth( const in vec3 v ) {
	return dot( v, UnpackFactors3 );
}
float unpackRGToDepth( const in vec2 v ) {
	return v.r * UnpackFactors2.r + v.g * UnpackFactors2.g;
}
vec4 pack2HalfToRGBA( const in vec2 v ) {
	vec4 r = vec4( v.x, fract( v.x * 255.0 ), v.y, fract( v.y * 255.0 ) );
	return vec4( r.x - r.y / 255.0, r.y, r.z - r.w / 255.0, r.w );
}
vec2 unpackRGBATo2Half( const in vec4 v ) {
	return vec2( v.x + ( v.y / 255.0 ), v.z + ( v.w / 255.0 ) );
}
float viewZToOrthographicDepth( const in float viewZ, const in float near, const in float far ) {
	return ( viewZ + near ) / ( near - far );
}
float orthographicDepthToViewZ( const in float depth, const in float near, const in float far ) {
	#ifdef USE_REVERSED_DEPTH_BUFFER
	
		return depth * ( far - near ) - far;
	#else
		return depth * ( near - far ) - near;
	#endif
}
float viewZToPerspectiveDepth( const in float viewZ, const in float near, const in float far ) {
	return ( ( near + viewZ ) * far ) / ( ( far - near ) * viewZ );
}
float perspectiveDepthToViewZ( const in float depth, const in float near, const in float far ) {
	
	#ifdef USE_REVERSED_DEPTH_BUFFER
		return ( near * far ) / ( ( near - far ) * depth - near );
	#else
		return ( near * far ) / ( ( far - near ) * depth - far );
	#endif
}`,premultiplied_alpha_fragment:`#ifdef PREMULTIPLIED_ALPHA
	gl_FragColor.rgb *= gl_FragColor.a;
#endif`,project_vertex:`vec4 mvPosition = vec4( transformed, 1.0 );
#ifdef USE_BATCHING
	mvPosition = batchingMatrix * mvPosition;
#endif
#ifdef USE_INSTANCING
	mvPosition = instanceMatrix * mvPosition;
#endif
mvPosition = modelViewMatrix * mvPosition;
gl_Position = projectionMatrix * mvPosition;`,dithering_fragment:`#ifdef DITHERING
	gl_FragColor.rgb = dithering( gl_FragColor.rgb );
#endif`,dithering_pars_fragment:`#ifdef DITHERING
	vec3 dithering( vec3 color ) {
		float grid_position = rand( gl_FragCoord.xy );
		vec3 dither_shift_RGB = vec3( 0.25 / 255.0, -0.25 / 255.0, 0.25 / 255.0 );
		dither_shift_RGB = mix( 2.0 * dither_shift_RGB, -2.0 * dither_shift_RGB, grid_position );
		return color + dither_shift_RGB;
	}
#endif`,roughnessmap_fragment:`float roughnessFactor = roughness;
#ifdef USE_ROUGHNESSMAP
	vec4 texelRoughness = texture2D( roughnessMap, vRoughnessMapUv );
	roughnessFactor *= texelRoughness.g;
#endif`,roughnessmap_pars_fragment:`#ifdef USE_ROUGHNESSMAP
	uniform sampler2D roughnessMap;
#endif`,shadowmap_pars_fragment:`#if NUM_SPOT_LIGHT_COORDS > 0
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#if NUM_SPOT_LIGHT_MAPS > 0
	uniform sampler2D spotLightMap[ NUM_SPOT_LIGHT_MAPS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_SUN_LIGHT_SHADOWS > 0
		#define SUN_LIGHT_CASCADES 2
		#if defined( SHADOWMAP_TYPE_PCF )
			uniform sampler2DShadow sunShadowMap[ NUM_SUN_LIGHT_SHADOWS ];
		#else
			uniform sampler2D sunShadowMap[ NUM_SUN_LIGHT_SHADOWS ];
		#endif
		uniform mat4 sunShadowMatrix[ NUM_SUN_LIGHT_SHADOWS * SUN_LIGHT_CASCADES ];
		uniform vec4 sunShadowCascade[ NUM_SUN_LIGHT_SHADOWS * SUN_LIGHT_CASCADES ];
		varying vec4 vSunShadowWorldPosition;
		varying vec3 vSunShadowWorldNormal;
		struct SunLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SunLightShadow sunLightShadows[ NUM_SUN_LIGHT_SHADOWS ];
	#endif
	#if NUM_DIR_LIGHT_SHADOWS > 0
		#if defined( SHADOWMAP_TYPE_PCF )
			uniform sampler2DShadow directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];
		#else
			uniform sampler2D directionalShadowMap[ NUM_DIR_LIGHT_SHADOWS ];
		#endif
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		#if defined( SHADOWMAP_TYPE_PCF )
			uniform sampler2DShadow spotShadowMap[ NUM_SPOT_LIGHT_SHADOWS ];
		#else
			uniform sampler2D spotShadowMap[ NUM_SPOT_LIGHT_SHADOWS ];
		#endif
		struct SpotLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		#if defined( SHADOWMAP_TYPE_PCF )
			uniform samplerCubeShadow pointShadowMap[ NUM_POINT_LIGHT_SHADOWS ];
		#elif defined( SHADOWMAP_TYPE_BASIC )
			uniform samplerCube pointShadowMap[ NUM_POINT_LIGHT_SHADOWS ];
		#endif
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
	#if defined( SHADOWMAP_TYPE_PCF )
		float interleavedGradientNoise( vec2 position ) {
			return fract( 52.9829189 * fract( dot( position, vec2( 0.06711056, 0.00583715 ) ) ) );
		}
		vec2 vogelDiskSample( int sampleIndex, int samplesCount, float phi ) {
			const float goldenAngle = 2.399963229728653;
			float r = sqrt( ( float( sampleIndex ) + 0.5 ) / float( samplesCount ) );
			float theta = float( sampleIndex ) * goldenAngle + phi;
			return vec2( cos( theta ), sin( theta ) ) * r;
		}
	#endif
	#if defined( SHADOWMAP_TYPE_PCF )
		float getShadow( sampler2DShadow shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
			float shadow = 1.0;
			shadowCoord.xyz /= shadowCoord.w;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				shadowCoord.z -= shadowBias;
			#else
				shadowCoord.z += shadowBias;
			#endif
			bool inFrustum = shadowCoord.x >= 0.0 && shadowCoord.x <= 1.0 && shadowCoord.y >= 0.0 && shadowCoord.y <= 1.0;
			bool frustumTest = inFrustum && shadowCoord.z <= 1.0;
			if ( frustumTest ) {
				vec2 texelSize = vec2( 1.0 ) / shadowMapSize;
				vec2 radius = shadowRadius * texelSize;
				float phi = interleavedGradientNoise( gl_FragCoord.xy ) * PI2;
				shadow = (
					texture( shadowMap, vec3( shadowCoord.xy + vogelDiskSample( 0, 5, phi ) * radius, shadowCoord.z ) ) +
					texture( shadowMap, vec3( shadowCoord.xy + vogelDiskSample( 1, 5, phi ) * radius, shadowCoord.z ) ) +
					texture( shadowMap, vec3( shadowCoord.xy + vogelDiskSample( 2, 5, phi ) * radius, shadowCoord.z ) ) +
					texture( shadowMap, vec3( shadowCoord.xy + vogelDiskSample( 3, 5, phi ) * radius, shadowCoord.z ) ) +
					texture( shadowMap, vec3( shadowCoord.xy + vogelDiskSample( 4, 5, phi ) * radius, shadowCoord.z ) )
				) * 0.2;
			}
			return mix( 1.0, shadow, shadowIntensity );
		}
	#elif defined( SHADOWMAP_TYPE_VSM )
		float getShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
			float shadow = 1.0;
			shadowCoord.xyz /= shadowCoord.w;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				shadowCoord.z -= shadowBias;
			#else
				shadowCoord.z += shadowBias;
			#endif
			bool inFrustum = shadowCoord.x >= 0.0 && shadowCoord.x <= 1.0 && shadowCoord.y >= 0.0 && shadowCoord.y <= 1.0;
			bool frustumTest = inFrustum && shadowCoord.z <= 1.0;
			if ( frustumTest ) {
				vec2 distribution = texture2D( shadowMap, shadowCoord.xy ).rg;
				float mean = distribution.x;
				float variance = distribution.y * distribution.y;
				#ifdef USE_REVERSED_DEPTH_BUFFER
					float hard_shadow = step( mean, shadowCoord.z );
				#else
					float hard_shadow = step( shadowCoord.z, mean );
				#endif
				
				if ( hard_shadow == 1.0 ) {
					shadow = 1.0;
				} else {
					variance = max( variance, 0.0000001 );
					float d = shadowCoord.z - mean;
					float p_max = variance / ( variance + d * d );
					p_max = clamp( ( p_max - 0.3 ) / 0.65, 0.0, 1.0 );
					shadow = max( hard_shadow, p_max );
				}
			}
			return mix( 1.0, shadow, shadowIntensity );
		}
	#else
		float getShadow( sampler2D shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord ) {
			float shadow = 1.0;
			shadowCoord.xyz /= shadowCoord.w;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				shadowCoord.z -= shadowBias;
			#else
				shadowCoord.z += shadowBias;
			#endif
			bool inFrustum = shadowCoord.x >= 0.0 && shadowCoord.x <= 1.0 && shadowCoord.y >= 0.0 && shadowCoord.y <= 1.0;
			bool frustumTest = inFrustum && shadowCoord.z <= 1.0;
			if ( frustumTest ) {
				float depth = texture2D( shadowMap, shadowCoord.xy ).r;
				#ifdef USE_REVERSED_DEPTH_BUFFER
					shadow = step( depth, shadowCoord.z );
				#else
					shadow = step( shadowCoord.z, depth );
				#endif
			}
			return mix( 1.0, shadow, shadowIntensity );
		}
	#endif
	#if NUM_SUN_LIGHT_SHADOWS > 0
		float getSunShadow(
			#if defined( SHADOWMAP_TYPE_PCF )
				sampler2DShadow shadowMap,
			#else
				sampler2D shadowMap,
			#endif
			SunLightShadow sunLightShadow,
			int shadowIndex
		) {
			vec4 shadowWorldPosition = vec4( vSunShadowWorldPosition.xyz + vSunShadowWorldNormal * sunLightShadow.shadowNormalBias, 1.0 );
			float viewDepth = vSunShadowWorldPosition.w;
			int cascadeOffset = shadowIndex * SUN_LIGHT_CASCADES;
			float shadow = 1.0;
			for ( int i = SUN_LIGHT_CASCADES - 1; i >= 0; i -- ) {
				vec4 cascade = sunShadowCascade[ cascadeOffset + i ];
				if ( viewDepth >= cascade.x && viewDepth < cascade.y ) {
					float cascadeShadow = getShadow(
						shadowMap,
						sunLightShadow.shadowMapSize,
						sunLightShadow.shadowIntensity,
						sunLightShadow.shadowBias,
						sunLightShadow.shadowRadius,
						sunShadowMatrix[ cascadeOffset + i ] * shadowWorldPosition
					);
					shadow = mix( cascadeShadow, shadow, smoothstep( cascade.z, cascade.y, viewDepth ) );
				}
			}
			return shadow;
		}
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
	#if defined( SHADOWMAP_TYPE_PCF )
	float getPointShadow( samplerCubeShadow shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord, float shadowCameraNear, float shadowCameraFar ) {
		float shadow = 1.0;
		vec3 lightToPosition = shadowCoord.xyz;
		vec3 bd3D = normalize( lightToPosition );
		vec3 absVec = abs( lightToPosition );
		float viewSpaceZ = max( max( absVec.x, absVec.y ), absVec.z );
		if ( viewSpaceZ - shadowCameraFar <= 0.0 && viewSpaceZ - shadowCameraNear >= 0.0 ) {
			float lightDistance = length( lightToPosition );
			float depthRange = shadowCameraFar - shadowCameraNear;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				float depthA = - shadowCameraNear / depthRange - shadowBias;
				float depthB = shadowCameraNear * shadowCameraFar / ( depthRange * lightDistance );
			#else
				float depthA = shadowCameraFar / depthRange + shadowBias;
				float depthB = - shadowCameraNear * shadowCameraFar / ( depthRange * lightDistance );
			#endif
			float texelSize = shadowRadius / shadowMapSize.x;
			vec3 absDir = abs( bd3D );
			vec3 tangent = absDir.x > absDir.z ? vec3( 0.0, 1.0, 0.0 ) : vec3( 1.0, 0.0, 0.0 );
			tangent = normalize( cross( bd3D, tangent ) );
			vec3 bitangent = cross( bd3D, tangent );
			float phi = interleavedGradientNoise( gl_FragCoord.xy ) * PI2;
			shadow = 0.0;
			for ( int i = 0; i < 5; i ++ ) {
				vec2 offset = vogelDiskSample( i, 5, phi );
				vec3 direction = bd3D + ( tangent * offset.x + bitangent * offset.y ) * texelSize;
				vec3 absDirection = abs( direction );
				float dp = depthA + depthB / max( max( absDirection.x, absDirection.y ), absDirection.z );
				shadow += texture( shadowMap, vec4( direction, dp ) );
			}
			shadow *= 0.2;
		}
		return mix( 1.0, shadow, shadowIntensity );
	}
	#elif defined( SHADOWMAP_TYPE_BASIC )
	float getPointShadow( samplerCube shadowMap, vec2 shadowMapSize, float shadowIntensity, float shadowBias, float shadowRadius, vec4 shadowCoord, float shadowCameraNear, float shadowCameraFar ) {
		float shadow = 1.0;
		vec3 lightToPosition = shadowCoord.xyz;
		vec3 absVec = abs( lightToPosition );
		float viewSpaceZ = max( max( absVec.x, absVec.y ), absVec.z );
		if ( viewSpaceZ - shadowCameraFar <= 0.0 && viewSpaceZ - shadowCameraNear >= 0.0 ) {
			float dp = ( shadowCameraFar * ( viewSpaceZ - shadowCameraNear ) ) / ( viewSpaceZ * ( shadowCameraFar - shadowCameraNear ) );
			dp += shadowBias;
			vec3 bd3D = normalize( lightToPosition );
			float depth = textureCube( shadowMap, bd3D ).r;
			#ifdef USE_REVERSED_DEPTH_BUFFER
				depth = 1.0 - depth;
			#endif
			shadow = step( dp, depth );
		}
		return mix( 1.0, shadow, shadowIntensity );
	}
	#endif
	#endif
#endif`,shadowmap_pars_vertex:`#if NUM_SPOT_LIGHT_COORDS > 0
	uniform mat4 spotLightMatrix[ NUM_SPOT_LIGHT_COORDS ];
	varying vec4 vSpotLightCoord[ NUM_SPOT_LIGHT_COORDS ];
#endif
#ifdef USE_SHADOWMAP
	#if NUM_SUN_LIGHT_SHADOWS > 0
		varying vec4 vSunShadowWorldPosition;
		varying vec3 vSunShadowWorldNormal;
	#endif
	#if NUM_DIR_LIGHT_SHADOWS > 0
		uniform mat4 directionalShadowMatrix[ NUM_DIR_LIGHT_SHADOWS ];
		varying vec4 vDirectionalShadowCoord[ NUM_DIR_LIGHT_SHADOWS ];
		struct DirectionalLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform DirectionalLightShadow directionalLightShadows[ NUM_DIR_LIGHT_SHADOWS ];
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
		struct SpotLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
		};
		uniform SpotLightShadow spotLightShadows[ NUM_SPOT_LIGHT_SHADOWS ];
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		uniform mat4 pointShadowMatrix[ NUM_POINT_LIGHT_SHADOWS ];
		varying vec4 vPointShadowCoord[ NUM_POINT_LIGHT_SHADOWS ];
		struct PointLightShadow {
			float shadowIntensity;
			float shadowBias;
			float shadowNormalBias;
			float shadowRadius;
			vec2 shadowMapSize;
			float shadowCameraNear;
			float shadowCameraFar;
		};
		uniform PointLightShadow pointLightShadows[ NUM_POINT_LIGHT_SHADOWS ];
	#endif
#endif`,shadowmap_vertex:`#if ( defined( USE_SHADOWMAP ) && ( NUM_DIR_LIGHT_SHADOWS > 0 || NUM_SUN_LIGHT_SHADOWS > 0 || NUM_POINT_LIGHT_SHADOWS > 0 ) ) || ( NUM_SPOT_LIGHT_COORDS > 0 )
	#ifdef HAS_NORMAL
		vec3 shadowWorldNormal = transformNormalByInverseViewMatrix( transformedNormal, viewMatrix );
	#else
		vec3 shadowWorldNormal = vec3( 0.0 );
	#endif
	vec4 shadowWorldPosition;
#endif
#if defined( USE_SHADOWMAP )
	#if NUM_SUN_LIGHT_SHADOWS > 0
		vSunShadowWorldPosition = vec4( worldPosition.xyz, - mvPosition.z );
		vSunShadowWorldNormal = shadowWorldNormal;
	#endif
	#if NUM_DIR_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * directionalLightShadows[ i ].shadowNormalBias, 0 );
			vDirectionalShadowCoord[ i ] = directionalShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0
		#pragma unroll_loop_start
		for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
			shadowWorldPosition = worldPosition + vec4( shadowWorldNormal * pointLightShadows[ i ].shadowNormalBias, 0 );
			vPointShadowCoord[ i ] = pointShadowMatrix[ i ] * shadowWorldPosition;
		}
		#pragma unroll_loop_end
	#endif
#endif
#if NUM_SPOT_LIGHT_COORDS > 0
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_COORDS; i ++ ) {
		shadowWorldPosition = worldPosition;
		#if ( defined( USE_SHADOWMAP ) && UNROLLED_LOOP_INDEX < NUM_SPOT_LIGHT_SHADOWS )
			shadowWorldPosition.xyz += shadowWorldNormal * spotLightShadows[ i ].shadowNormalBias;
		#endif
		vSpotLightCoord[ i ] = spotLightMatrix[ i ] * shadowWorldPosition;
	}
	#pragma unroll_loop_end
#endif`,shadowmask_pars_fragment:`float getShadowMask() {
	float shadow = 1.0;
	#ifdef USE_SHADOWMAP
	#if NUM_SUN_LIGHT_SHADOWS > 0
	SunLightShadow sunLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SUN_LIGHT_SHADOWS; i ++ ) {
		sunLight = sunLightShadows[ i ];
		shadow *= receiveShadow ? getSunShadow( sunShadowMap[ i ], sunLight, UNROLLED_LOOP_INDEX ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_DIR_LIGHT_SHADOWS > 0
	DirectionalLightShadow directionalLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_DIR_LIGHT_SHADOWS; i ++ ) {
		directionalLight = directionalLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( directionalShadowMap[ i ], directionalLight.shadowMapSize, directionalLight.shadowIntensity, directionalLight.shadowBias, directionalLight.shadowRadius, vDirectionalShadowCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_SPOT_LIGHT_SHADOWS > 0
	SpotLightShadow spotLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_SPOT_LIGHT_SHADOWS; i ++ ) {
		spotLight = spotLightShadows[ i ];
		shadow *= receiveShadow ? getShadow( spotShadowMap[ i ], spotLight.shadowMapSize, spotLight.shadowIntensity, spotLight.shadowBias, spotLight.shadowRadius, vSpotLightCoord[ i ] ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#if NUM_POINT_LIGHT_SHADOWS > 0 && ( defined( SHADOWMAP_TYPE_PCF ) || defined( SHADOWMAP_TYPE_BASIC ) )
	PointLightShadow pointLight;
	#pragma unroll_loop_start
	for ( int i = 0; i < NUM_POINT_LIGHT_SHADOWS; i ++ ) {
		pointLight = pointLightShadows[ i ];
		shadow *= receiveShadow ? getPointShadow( pointShadowMap[ i ], pointLight.shadowMapSize, pointLight.shadowIntensity, pointLight.shadowBias, pointLight.shadowRadius, vPointShadowCoord[ i ], pointLight.shadowCameraNear, pointLight.shadowCameraFar ) : 1.0;
	}
	#pragma unroll_loop_end
	#endif
	#endif
	return shadow;
}`,skinbase_vertex:`#ifdef USE_SKINNING
	mat4 boneMatX = getBoneMatrix( skinIndex.x );
	mat4 boneMatY = getBoneMatrix( skinIndex.y );
	mat4 boneMatZ = getBoneMatrix( skinIndex.z );
	mat4 boneMatW = getBoneMatrix( skinIndex.w );
#endif`,skinning_pars_vertex:`#ifdef USE_SKINNING
	uniform mat4 bindMatrix;
	uniform mat4 bindMatrixInverse;
	uniform highp sampler2D boneTexture;
	mat4 getBoneMatrix( const in float i ) {
		int size = textureSize( boneTexture, 0 ).x;
		int j = int( i ) * 4;
		int x = j % size;
		int y = j / size;
		vec4 v1 = texelFetch( boneTexture, ivec2( x, y ), 0 );
		vec4 v2 = texelFetch( boneTexture, ivec2( x + 1, y ), 0 );
		vec4 v3 = texelFetch( boneTexture, ivec2( x + 2, y ), 0 );
		vec4 v4 = texelFetch( boneTexture, ivec2( x + 3, y ), 0 );
		return mat4( v1, v2, v3, v4 );
	}
#endif`,skinning_vertex:`#ifdef USE_SKINNING
	vec4 skinVertex = bindMatrix * vec4( transformed, 1.0 );
	vec4 skinned = vec4( 0.0 );
	skinned += boneMatX * skinVertex * skinWeight.x;
	skinned += boneMatY * skinVertex * skinWeight.y;
	skinned += boneMatZ * skinVertex * skinWeight.z;
	skinned += boneMatW * skinVertex * skinWeight.w;
	transformed = ( bindMatrixInverse * skinned ).xyz;
#endif`,skinnormal_vertex:`#ifdef USE_SKINNING
	mat4 skinMatrix = mat4( 0.0 );
	skinMatrix += skinWeight.x * boneMatX;
	skinMatrix += skinWeight.y * boneMatY;
	skinMatrix += skinWeight.z * boneMatZ;
	skinMatrix += skinWeight.w * boneMatW;
	skinMatrix = bindMatrixInverse * skinMatrix * bindMatrix;
	objectNormal = vec4( skinMatrix * vec4( objectNormal, 0.0 ) ).xyz;
	#ifdef USE_TANGENT
		objectTangent = vec4( skinMatrix * vec4( objectTangent, 0.0 ) ).xyz;
	#endif
#endif`,specularmap_fragment:`float specularStrength;
#ifdef USE_SPECULARMAP
	vec4 texelSpecular = texture2D( specularMap, vSpecularMapUv );
	specularStrength = texelSpecular.r;
#else
	specularStrength = 1.0;
#endif`,specularmap_pars_fragment:`#ifdef USE_SPECULARMAP
	uniform sampler2D specularMap;
#endif`,tonemapping_fragment:`#if defined( TONE_MAPPING )
	gl_FragColor.rgb = toneMapping( gl_FragColor.rgb );
#endif`,tonemapping_pars_fragment:`#ifndef saturate
#define saturate( a ) clamp( a, 0.0, 1.0 )
#endif
uniform float toneMappingExposure;
vec3 LinearToneMapping( vec3 color ) {
	return saturate( toneMappingExposure * color );
}
vec3 ReinhardToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	return saturate( color / ( vec3( 1.0 ) + color ) );
}
vec3 CineonToneMapping( vec3 color ) {
	color *= toneMappingExposure;
	color = max( vec3( 0.0 ), color - 0.004 );
	return pow( ( color * ( 6.2 * color + 0.5 ) ) / ( color * ( 6.2 * color + 1.7 ) + 0.06 ), vec3( 2.2 ) );
}
vec3 RRTAndODTFit( vec3 v ) {
	vec3 a = v * ( v + 0.0245786 ) - 0.000090537;
	vec3 b = v * ( 0.983729 * v + 0.4329510 ) + 0.238081;
	return a / b;
}
vec3 ACESFilmicToneMapping( vec3 color ) {
	const mat3 ACESInputMat = mat3(
		vec3( 0.59719, 0.07600, 0.02840 ),		vec3( 0.35458, 0.90834, 0.13383 ),
		vec3( 0.04823, 0.01566, 0.83777 )
	);
	const mat3 ACESOutputMat = mat3(
		vec3(  1.60475, -0.10208, -0.00327 ),		vec3( -0.53108,  1.10813, -0.07276 ),
		vec3( -0.07367, -0.00605,  1.07602 )
	);
	color *= toneMappingExposure / 0.6;
	color = ACESInputMat * color;
	color = RRTAndODTFit( color );
	color = ACESOutputMat * color;
	return saturate( color );
}
const mat3 LINEAR_REC2020_TO_LINEAR_SRGB = mat3(
	vec3( 1.6605, - 0.1246, - 0.0182 ),
	vec3( - 0.5876, 1.1329, - 0.1006 ),
	vec3( - 0.0728, - 0.0083, 1.1187 )
);
const mat3 LINEAR_SRGB_TO_LINEAR_REC2020 = mat3(
	vec3( 0.6274, 0.0691, 0.0164 ),
	vec3( 0.3293, 0.9195, 0.0880 ),
	vec3( 0.0433, 0.0113, 0.8956 )
);
vec3 agxDefaultContrastApprox( vec3 x ) {
	vec3 x2 = x * x;
	vec3 x4 = x2 * x2;
	return + 15.5 * x4 * x2
		- 40.14 * x4 * x
		+ 31.96 * x4
		- 6.868 * x2 * x
		+ 0.4298 * x2
		+ 0.1191 * x
		- 0.00232;
}
vec3 AgXToneMapping( vec3 color ) {
	const mat3 AgXInsetMatrix = mat3(
		vec3( 0.856627153315983, 0.137318972929847, 0.11189821299995 ),
		vec3( 0.0951212405381588, 0.761241990602591, 0.0767994186031903 ),
		vec3( 0.0482516061458583, 0.101439036467562, 0.811302368396859 )
	);
	const mat3 AgXOutsetMatrix = mat3(
		vec3( 1.1271005818144368, - 0.1413297634984383, - 0.14132976349843826 ),
		vec3( - 0.11060664309660323, 1.157823702216272, - 0.11060664309660294 ),
		vec3( - 0.016493938717834573, - 0.016493938717834257, 1.2519364065950405 )
	);
	const float AgxMinEv = - 12.47393;	const float AgxMaxEv = 4.026069;
	color *= toneMappingExposure;
	color = LINEAR_SRGB_TO_LINEAR_REC2020 * color;
	color = AgXInsetMatrix * color;
	color = max( color, 1e-10 );	color = log2( color );
	color = ( color - AgxMinEv ) / ( AgxMaxEv - AgxMinEv );
	color = clamp( color, 0.0, 1.0 );
	color = agxDefaultContrastApprox( color );
	color = AgXOutsetMatrix * color;
	color = pow( max( vec3( 0.0 ), color ), vec3( 2.2 ) );
	color = LINEAR_REC2020_TO_LINEAR_SRGB * color;
	color = clamp( color, 0.0, 1.0 );
	return color;
}
vec3 NeutralToneMapping( vec3 color ) {
	const float StartCompression = 0.8 - 0.04;
	const float Desaturation = 0.15;
	color *= toneMappingExposure;
	float x = min( color.r, min( color.g, color.b ) );
	float offset = x < 0.08 ? x - 6.25 * x * x : 0.04;
	color -= offset;
	float peak = max( color.r, max( color.g, color.b ) );
	if ( peak < StartCompression ) return color;
	float d = 1. - StartCompression;
	float newPeak = 1. - d * d / ( peak + d - StartCompression );
	color *= newPeak / peak;
	float g = 1. - 1. / ( Desaturation * ( peak - newPeak ) + 1. );
	return mix( color, vec3( newPeak ), g );
}
vec3 CustomToneMapping( vec3 color ) { return color; }`,transmission_fragment:`#ifdef USE_TRANSMISSION
	material.transmission = transmission;
	material.transmissionAlpha = 1.0;
	material.thickness = thickness;
	material.attenuationDistance = attenuationDistance;
	material.attenuationColor = attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		material.transmission *= texture2D( transmissionMap, vTransmissionMapUv ).r;
	#endif
	#ifdef USE_THICKNESSMAP
		material.thickness *= texture2D( thicknessMap, vThicknessMapUv ).g;
	#endif
	vec3 pos = vWorldPosition;
	vec3 v = normalize( cameraPosition - pos );
	vec3 n = transformNormalByInverseViewMatrix( normal, viewMatrix );
	vec4 transmitted = getIBLVolumeRefraction(
		n, v, material.roughness, material.diffuseContribution, material.specularColorBlended, material.specularF90,
		pos, modelMatrix, viewMatrix, projectionMatrix, material.dispersion, material.ior, material.thickness,
		material.attenuationColor, material.attenuationDistance );
	material.transmissionAlpha = mix( material.transmissionAlpha, transmitted.a, material.transmission );
	totalDiffuse = mix( totalDiffuse, transmitted.rgb, material.transmission );
#endif`,transmission_pars_fragment:`#ifdef USE_TRANSMISSION
	uniform float transmission;
	uniform float thickness;
	uniform float attenuationDistance;
	uniform vec3 attenuationColor;
	#ifdef USE_TRANSMISSIONMAP
		uniform sampler2D transmissionMap;
	#endif
	#ifdef USE_THICKNESSMAP
		uniform sampler2D thicknessMap;
	#endif
	uniform vec2 transmissionSamplerSize;
	uniform sampler2D transmissionSamplerMap;
	uniform mat4 modelMatrix;
	uniform mat4 projectionMatrix;
	varying vec3 vWorldPosition;
	float w0( float a ) {
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - a + 3.0 ) - 3.0 ) + 1.0 );
	}
	float w1( float a ) {
		return ( 1.0 / 6.0 ) * ( a *  a * ( 3.0 * a - 6.0 ) + 4.0 );
	}
	float w2( float a ){
		return ( 1.0 / 6.0 ) * ( a * ( a * ( - 3.0 * a + 3.0 ) + 3.0 ) + 1.0 );
	}
	float w3( float a ) {
		return ( 1.0 / 6.0 ) * ( a * a * a );
	}
	float g0( float a ) {
		return w0( a ) + w1( a );
	}
	float g1( float a ) {
		return w2( a ) + w3( a );
	}
	float h0( float a ) {
		return - 1.0 + w1( a ) / ( w0( a ) + w1( a ) );
	}
	float h1( float a ) {
		return 1.0 + w3( a ) / ( w2( a ) + w3( a ) );
	}
	vec4 bicubic( sampler2D tex, vec2 uv, vec4 texelSize, float lod ) {
		uv = uv * texelSize.zw + 0.5;
		vec2 iuv = floor( uv );
		vec2 fuv = fract( uv );
		float g0x = g0( fuv.x );
		float g1x = g1( fuv.x );
		float h0x = h0( fuv.x );
		float h1x = h1( fuv.x );
		float h0y = h0( fuv.y );
		float h1y = h1( fuv.y );
		vec2 p0 = ( vec2( iuv.x + h0x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p1 = ( vec2( iuv.x + h1x, iuv.y + h0y ) - 0.5 ) * texelSize.xy;
		vec2 p2 = ( vec2( iuv.x + h0x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		vec2 p3 = ( vec2( iuv.x + h1x, iuv.y + h1y ) - 0.5 ) * texelSize.xy;
		return g0( fuv.y ) * ( g0x * textureLod( tex, p0, lod ) + g1x * textureLod( tex, p1, lod ) ) +
			g1( fuv.y ) * ( g0x * textureLod( tex, p2, lod ) + g1x * textureLod( tex, p3, lod ) );
	}
	vec4 textureBicubic( sampler2D sampler, vec2 uv, float lod ) {
		vec2 fLodSize = vec2( textureSize( sampler, int( lod ) ) );
		vec2 cLodSize = vec2( textureSize( sampler, int( lod + 1.0 ) ) );
		vec2 fLodSizeInv = 1.0 / fLodSize;
		vec2 cLodSizeInv = 1.0 / cLodSize;
		vec4 fSample = bicubic( sampler, uv, vec4( fLodSizeInv, fLodSize ), floor( lod ) );
		vec4 cSample = bicubic( sampler, uv, vec4( cLodSizeInv, cLodSize ), ceil( lod ) );
		return mix( fSample, cSample, fract( lod ) );
	}
	vec3 getVolumeTransmissionRay( const in vec3 n, const in vec3 v, const in float thickness, const in float ior, const in mat4 modelMatrix ) {
		vec3 refractionVector = refract( - v, normalize( n ), 1.0 / ior );
		vec3 modelScale;
		modelScale.x = length( vec3( modelMatrix[ 0 ].xyz ) );
		modelScale.y = length( vec3( modelMatrix[ 1 ].xyz ) );
		modelScale.z = length( vec3( modelMatrix[ 2 ].xyz ) );
		return normalize( refractionVector ) * thickness * modelScale;
	}
	float applyIorToRoughness( const in float roughness, const in float ior ) {
		return roughness * clamp( ior * 2.0 - 2.0, 0.0, 1.0 );
	}
	vec4 getTransmissionSample( const in vec2 fragCoord, const in float roughness, const in float ior ) {
		float lod = log2( transmissionSamplerSize.x ) * applyIorToRoughness( roughness, ior );
		return textureBicubic( transmissionSamplerMap, fragCoord.xy, lod );
	}
	vec3 volumeAttenuation( const in float transmissionDistance, const in vec3 attenuationColor, const in float attenuationDistance ) {
		if ( isinf( attenuationDistance ) ) {
			return vec3( 1.0 );
		} else {
			vec3 attenuationCoefficient = -log( attenuationColor ) / attenuationDistance;
			vec3 transmittance = exp( - attenuationCoefficient * transmissionDistance );			return transmittance;
		}
	}
	vec4 getIBLVolumeRefraction( const in vec3 n, const in vec3 v, const in float roughness, const in vec3 diffuseColor,
		const in vec3 specularColor, const in float specularF90, const in vec3 position, const in mat4 modelMatrix,
		const in mat4 viewMatrix, const in mat4 projMatrix, const in float dispersion, const in float ior, const in float thickness,
		const in vec3 attenuationColor, const in float attenuationDistance ) {
		vec4 transmittedLight;
		vec3 transmittance;
		#ifdef USE_DISPERSION
			float halfSpread = ( ior - 1.0 ) * 0.025 * dispersion;
			vec3 iors = vec3( ior - halfSpread, ior, ior + halfSpread );
			for ( int i = 0; i < 3; i ++ ) {
				vec3 transmissionRay = getVolumeTransmissionRay( n, v, thickness, iors[ i ], modelMatrix );
				vec3 refractedRayExit = position + transmissionRay;
				vec4 ndcPos = projMatrix * viewMatrix * vec4( refractedRayExit, 1.0 );
				vec2 refractionCoords = ndcPos.xy / ndcPos.w;
				refractionCoords += 1.0;
				refractionCoords /= 2.0;
				vec4 transmissionSample = getTransmissionSample( refractionCoords, roughness, iors[ i ] );
				transmittedLight[ i ] = transmissionSample[ i ];
				transmittedLight.a += transmissionSample.a;
				transmittance[ i ] = diffuseColor[ i ] * volumeAttenuation( length( transmissionRay ), attenuationColor, attenuationDistance )[ i ];
			}
			transmittedLight.a /= 3.0;
		#else
			vec3 transmissionRay = getVolumeTransmissionRay( n, v, thickness, ior, modelMatrix );
			vec3 refractedRayExit = position + transmissionRay;
			vec4 ndcPos = projMatrix * viewMatrix * vec4( refractedRayExit, 1.0 );
			vec2 refractionCoords = ndcPos.xy / ndcPos.w;
			refractionCoords += 1.0;
			refractionCoords /= 2.0;
			transmittedLight = getTransmissionSample( refractionCoords, roughness, ior );
			transmittance = diffuseColor * volumeAttenuation( length( transmissionRay ), attenuationColor, attenuationDistance );
		#endif
		vec3 attenuatedColor = transmittance * transmittedLight.rgb;
		vec3 F = EnvironmentBRDF( n, v, specularColor, specularF90, roughness );
		float transmittanceFactor = ( transmittance.r + transmittance.g + transmittance.b ) / 3.0;
		return vec4( ( 1.0 - F ) * attenuatedColor, 1.0 - ( 1.0 - transmittedLight.a ) * transmittanceFactor );
	}
#endif`,uv_pars_fragment:`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_DIFFUSE_ROUGHNESSMAP
	varying vec2 vDiffuseRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_SPECULARMAP
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,uv_pars_vertex:`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	varying vec2 vUv;
#endif
#ifdef USE_MAP
	uniform mat3 mapTransform;
	varying vec2 vMapUv;
#endif
#ifdef USE_ALPHAMAP
	uniform mat3 alphaMapTransform;
	varying vec2 vAlphaMapUv;
#endif
#ifdef USE_LIGHTMAP
	uniform mat3 lightMapTransform;
	varying vec2 vLightMapUv;
#endif
#ifdef USE_AOMAP
	uniform mat3 aoMapTransform;
	varying vec2 vAoMapUv;
#endif
#ifdef USE_BUMPMAP
	uniform mat3 bumpMapTransform;
	varying vec2 vBumpMapUv;
#endif
#ifdef USE_NORMALMAP
	uniform mat3 normalMapTransform;
	varying vec2 vNormalMapUv;
#endif
#ifdef USE_DISPLACEMENTMAP
	uniform mat3 displacementMapTransform;
	varying vec2 vDisplacementMapUv;
#endif
#ifdef USE_EMISSIVEMAP
	uniform mat3 emissiveMapTransform;
	varying vec2 vEmissiveMapUv;
#endif
#ifdef USE_METALNESSMAP
	uniform mat3 metalnessMapTransform;
	varying vec2 vMetalnessMapUv;
#endif
#ifdef USE_ROUGHNESSMAP
	uniform mat3 roughnessMapTransform;
	varying vec2 vRoughnessMapUv;
#endif
#ifdef USE_DIFFUSE_ROUGHNESSMAP
	uniform mat3 diffuseRoughnessMapTransform;
	varying vec2 vDiffuseRoughnessMapUv;
#endif
#ifdef USE_ANISOTROPYMAP
	uniform mat3 anisotropyMapTransform;
	varying vec2 vAnisotropyMapUv;
#endif
#ifdef USE_CLEARCOATMAP
	uniform mat3 clearcoatMapTransform;
	varying vec2 vClearcoatMapUv;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	uniform mat3 clearcoatNormalMapTransform;
	varying vec2 vClearcoatNormalMapUv;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	uniform mat3 clearcoatRoughnessMapTransform;
	varying vec2 vClearcoatRoughnessMapUv;
#endif
#ifdef USE_SHEEN_COLORMAP
	uniform mat3 sheenColorMapTransform;
	varying vec2 vSheenColorMapUv;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	uniform mat3 sheenRoughnessMapTransform;
	varying vec2 vSheenRoughnessMapUv;
#endif
#ifdef USE_IRIDESCENCEMAP
	uniform mat3 iridescenceMapTransform;
	varying vec2 vIridescenceMapUv;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	uniform mat3 iridescenceThicknessMapTransform;
	varying vec2 vIridescenceThicknessMapUv;
#endif
#ifdef USE_SPECULARMAP
	uniform mat3 specularMapTransform;
	varying vec2 vSpecularMapUv;
#endif
#ifdef USE_SPECULAR_COLORMAP
	uniform mat3 specularColorMapTransform;
	varying vec2 vSpecularColorMapUv;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	uniform mat3 specularIntensityMapTransform;
	varying vec2 vSpecularIntensityMapUv;
#endif
#ifdef USE_TRANSMISSIONMAP
	uniform mat3 transmissionMapTransform;
	varying vec2 vTransmissionMapUv;
#endif
#ifdef USE_THICKNESSMAP
	uniform mat3 thicknessMapTransform;
	varying vec2 vThicknessMapUv;
#endif`,uv_vertex:`#if defined( USE_UV ) || defined( USE_ANISOTROPY )
	vUv = vec3( uv, 1 ).xy;
#endif
#ifdef USE_MAP
	vMapUv = ( mapTransform * vec3( MAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ALPHAMAP
	vAlphaMapUv = ( alphaMapTransform * vec3( ALPHAMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_LIGHTMAP
	vLightMapUv = ( lightMapTransform * vec3( LIGHTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_AOMAP
	vAoMapUv = ( aoMapTransform * vec3( AOMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_BUMPMAP
	vBumpMapUv = ( bumpMapTransform * vec3( BUMPMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_NORMALMAP
	vNormalMapUv = ( normalMapTransform * vec3( NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_DISPLACEMENTMAP
	vDisplacementMapUv = ( displacementMapTransform * vec3( DISPLACEMENTMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_EMISSIVEMAP
	vEmissiveMapUv = ( emissiveMapTransform * vec3( EMISSIVEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_METALNESSMAP
	vMetalnessMapUv = ( metalnessMapTransform * vec3( METALNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ROUGHNESSMAP
	vRoughnessMapUv = ( roughnessMapTransform * vec3( ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_DIFFUSE_ROUGHNESSMAP
	vDiffuseRoughnessMapUv = ( diffuseRoughnessMapTransform * vec3( DIFFUSE_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_ANISOTROPYMAP
	vAnisotropyMapUv = ( anisotropyMapTransform * vec3( ANISOTROPYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOATMAP
	vClearcoatMapUv = ( clearcoatMapTransform * vec3( CLEARCOATMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_NORMALMAP
	vClearcoatNormalMapUv = ( clearcoatNormalMapTransform * vec3( CLEARCOAT_NORMALMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_CLEARCOAT_ROUGHNESSMAP
	vClearcoatRoughnessMapUv = ( clearcoatRoughnessMapTransform * vec3( CLEARCOAT_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCEMAP
	vIridescenceMapUv = ( iridescenceMapTransform * vec3( IRIDESCENCEMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_IRIDESCENCE_THICKNESSMAP
	vIridescenceThicknessMapUv = ( iridescenceThicknessMapTransform * vec3( IRIDESCENCE_THICKNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_COLORMAP
	vSheenColorMapUv = ( sheenColorMapTransform * vec3( SHEEN_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SHEEN_ROUGHNESSMAP
	vSheenRoughnessMapUv = ( sheenRoughnessMapTransform * vec3( SHEEN_ROUGHNESSMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULARMAP
	vSpecularMapUv = ( specularMapTransform * vec3( SPECULARMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_COLORMAP
	vSpecularColorMapUv = ( specularColorMapTransform * vec3( SPECULAR_COLORMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_SPECULAR_INTENSITYMAP
	vSpecularIntensityMapUv = ( specularIntensityMapTransform * vec3( SPECULAR_INTENSITYMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_TRANSMISSIONMAP
	vTransmissionMapUv = ( transmissionMapTransform * vec3( TRANSMISSIONMAP_UV, 1 ) ).xy;
#endif
#ifdef USE_THICKNESSMAP
	vThicknessMapUv = ( thicknessMapTransform * vec3( THICKNESSMAP_UV, 1 ) ).xy;
#endif`,worldpos_vertex:`#if defined( USE_ENVMAP ) || defined( DISTANCE ) || defined ( USE_SHADOWMAP ) || defined ( USE_TRANSMISSION ) || NUM_SPOT_LIGHT_COORDS > 0
	vec4 worldPosition = vec4( transformed, 1.0 );
	#ifdef USE_BATCHING
		worldPosition = batchingMatrix * worldPosition;
	#endif
	#ifdef USE_INSTANCING
		worldPosition = instanceMatrix * worldPosition;
	#endif
	worldPosition = modelMatrix * worldPosition;
#endif`,background_vert:`varying vec2 vUv;
uniform mat3 uvTransform;
void main() {
	vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	gl_Position = vec4( position.xy, 1.0, 1.0 );
}`,background_frag:`uniform sampler2D t2D;
uniform float backgroundIntensity;
varying vec2 vUv;
void main() {
	vec4 texColor = texture2D( t2D, vUv );
	#ifdef DECODE_VIDEO_TEXTURE
		texColor = vec4( mix( pow( texColor.rgb * 0.9478672986 + vec3( 0.0521327014 ), vec3( 2.4 ) ), texColor.rgb * 0.0773993808, vec3( lessThanEqual( texColor.rgb, vec3( 0.04045 ) ) ) ), texColor.w );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,backgroundCube_vert:`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,backgroundCube_frag:`uniform float backgroundBlurriness;
uniform float backgroundIntensity;
uniform mat3 backgroundRotation;
varying vec3 vWorldDirection;
#include <envmap_common_pars_fragment>
void main() {
	#ifdef ENVMAP_TYPE_PMREM
		vec4 texColor = textureLod( envMap, backgroundRotation * vWorldDirection, roughnessToMip( backgroundBlurriness ) );
	#else
		vec4 texColor = textureCube( envMap, backgroundRotation * vWorldDirection );
	#endif
	texColor.rgb *= backgroundIntensity;
	gl_FragColor = texColor;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,cube_vert:`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
	gl_Position.z = gl_Position.w;
}`,cube_frag:`uniform samplerCube tCube;
uniform float tFlip;
uniform float opacity;
varying vec3 vWorldDirection;
void main() {
	vec4 texColor = textureCube( tCube, vec3( tFlip * vWorldDirection.x, vWorldDirection.yz ) );
	gl_FragColor = texColor;
	gl_FragColor.a *= opacity;
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,depth_vert:`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
varying vec2 vHighPrecisionZW;
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#include <morphinstance_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vHighPrecisionZW = gl_Position.zw;
}`,depth_frag:`#if DEPTH_PACKING == 3200
	uniform float opacity;
#endif
#include <common>
#include <packing>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
varying vec2 vHighPrecisionZW;
void main() {
	vec4 diffuseColor = vec4( 1.0 );
	#include <clipping_planes_fragment>
	#if DEPTH_PACKING == 3200
		diffuseColor.a = opacity;
	#endif
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <logdepthbuf_fragment>
	#ifdef USE_REVERSED_DEPTH_BUFFER
		float fragCoordZ = vHighPrecisionZW[ 0 ] / vHighPrecisionZW[ 1 ];
	#else
		float fragCoordZ = 0.5 * vHighPrecisionZW[ 0 ] / vHighPrecisionZW[ 1 ] + 0.5;
	#endif
	#if DEPTH_PACKING == 3200
		gl_FragColor = vec4( vec3( 1.0 - fragCoordZ ), opacity );
	#elif DEPTH_PACKING == 3201
		gl_FragColor = packDepthToRGBA( fragCoordZ );
	#elif DEPTH_PACKING == 3202
		gl_FragColor = vec4( packDepthToRGB( fragCoordZ ), 1.0 );
	#elif DEPTH_PACKING == 3203
		gl_FragColor = vec4( packDepthToRG( fragCoordZ ), 0.0, 1.0 );
	#endif
}`,distance_vert:`#define DISTANCE
varying vec3 vWorldPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <skinbase_vertex>
	#include <morphinstance_vertex>
	#ifdef USE_DISPLACEMENTMAP
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <worldpos_vertex>
	#include <clipping_planes_vertex>
	vWorldPosition = worldPosition.xyz;
}`,distance_frag:`#define DISTANCE
uniform vec3 referencePosition;
uniform float nearDistance;
uniform float farDistance;
varying vec3 vWorldPosition;
#include <common>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( 1.0 );
	#include <clipping_planes_fragment>
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	float dist = length( vWorldPosition - referencePosition );
	dist = ( dist - nearDistance ) / ( farDistance - nearDistance );
	dist = saturate( dist );
	gl_FragColor = vec4( dist, 0.0, 0.0, 1.0 );
}`,equirect_vert:`varying vec3 vWorldDirection;
#include <common>
void main() {
	vWorldDirection = transformDirection( position, modelMatrix );
	#include <begin_vertex>
	#include <project_vertex>
}`,equirect_frag:`uniform sampler2D tEquirect;
varying vec3 vWorldDirection;
#include <common>
void main() {
	vec3 direction = normalize( vWorldDirection );
	vec2 sampleUV = equirectUv( direction );
	gl_FragColor = texture2D( tEquirect, sampleUV );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
}`,linedashed_vert:`uniform float scale;
attribute float lineDistance;
varying float vLineDistance;
#include <common>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	vLineDistance = scale * lineDistance;
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,linedashed_frag:`uniform vec3 diffuse;
uniform float opacity;
uniform float dashSize;
uniform float totalSize;
varying float vLineDistance;
#include <common>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	if ( mod( vLineDistance, totalSize ) > dashSize ) {
		discard;
	}
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,meshbasic_vert:`#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#if defined ( USE_ENVMAP ) || defined ( USE_SKINNING )
		#include <beginnormal_vertex>
		#include <morphnormal_vertex>
		#include <skinbase_vertex>
		#include <skinnormal_vertex>
		#include <defaultnormal_vertex>
	#endif
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <fog_vertex>
}`,meshbasic_frag:`uniform vec3 diffuse;
uniform float opacity;
#ifndef FLAT_SHADED
	varying vec3 vNormal;
#endif
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <fog_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	#ifdef USE_LIGHTMAP
		vec4 lightMapTexel = texture2D( lightMap, vLightMapUv );
		reflectedLight.indirectDiffuse += lightMapTexel.rgb * lightMapIntensity * RECIPROCAL_PI;
	#else
		reflectedLight.indirectDiffuse += vec3( 1.0 );
	#endif
	#include <aomap_fragment>
	reflectedLight.indirectDiffuse *= diffuseColor.rgb;
	vec3 outgoingLight = reflectedLight.indirectDiffuse;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,meshlambert_vert:`#define LAMBERT
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,meshlambert_frag:`#define LAMBERT
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <envmap_physical_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_lambert_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_lambert_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,meshmatcap_vert:`#define MATCAP
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <color_pars_vertex>
#include <displacementmap_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
	vViewPosition = - mvPosition.xyz;
}`,meshmatcap_frag:`#define MATCAP
uniform vec3 diffuse;
uniform float opacity;
uniform sampler2D matcap;
varying vec3 vViewPosition;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	vec3 viewDir = normalize( vViewPosition );
	vec3 x = normalize( vec3( viewDir.z, 0.0, - viewDir.x ) );
	vec3 y = cross( viewDir, x );
	vec2 uv = vec2( dot( x, normal ), dot( y, normal ) ) * 0.495 + 0.5;
	#ifdef USE_MATCAP
		vec4 matcapColor = texture2D( matcap, uv );
	#else
		vec4 matcapColor = vec4( vec3( mix( 0.2, 0.8, uv.y ) ), 1.0 );
	#endif
	vec3 outgoingLight = diffuseColor.rgb * matcapColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,meshnormal_vert:`#define NORMAL
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	vViewPosition = - mvPosition.xyz;
#endif
}`,meshnormal_frag:`#define NORMAL
uniform float opacity;
#if defined( FLAT_SHADED ) || defined( USE_BUMPMAP ) || defined( USE_NORMALMAP_TANGENTSPACE )
	varying vec3 vViewPosition;
#endif
#include <uv_pars_fragment>
#include <normal_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( 0.0, 0.0, 0.0, opacity );
	#include <clipping_planes_fragment>
	#include <logdepthbuf_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	gl_FragColor = vec4( normalize( normal ) * 0.5 + 0.5, diffuseColor.a );
	#ifdef OPAQUE
		gl_FragColor.a = 1.0;
	#endif
}`,meshphong_vert:`#define PHONG
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <envmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <envmap_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,meshphong_frag:`#define PHONG
uniform vec3 diffuse;
uniform vec3 emissive;
uniform vec3 specular;
uniform float shininess;
uniform float opacity;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_pars_fragment>
#include <envmap_physical_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_phong_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <specularmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <specularmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_phong_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + reflectedLight.directSpecular + reflectedLight.indirectSpecular + totalEmissiveRadiance;
	#include <envmap_fragment>
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,meshphysical_vert:`#define STANDARD
varying vec3 vViewPosition;
#ifdef USE_TRANSMISSION
	varying vec3 vWorldPosition;
#endif
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
#ifdef USE_TRANSMISSION
	vWorldPosition = worldPosition.xyz;
#endif
}`,meshphysical_frag:`#define STANDARD
#ifdef PHYSICAL
	#define IOR
	#define USE_SPECULAR
#endif
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float roughness;
uniform float metalness;
uniform float opacity;
#ifdef IOR
	uniform float ior;
#endif
#ifdef USE_SPECULAR
	uniform float specularIntensity;
	uniform vec3 specularColor;
	#ifdef USE_SPECULAR_COLORMAP
		uniform sampler2D specularColorMap;
	#endif
	#ifdef USE_SPECULAR_INTENSITYMAP
		uniform sampler2D specularIntensityMap;
	#endif
#endif
#ifdef USE_CLEARCOAT
	uniform float clearcoat;
	uniform float clearcoatRoughness;
#endif
#ifdef USE_DIFFUSE_ROUGHNESS
	uniform float diffuseRoughness;
	#ifdef USE_DIFFUSE_ROUGHNESSMAP
		uniform sampler2D diffuseRoughnessMap;
	#endif
#endif
#ifdef USE_DISPERSION
	uniform float dispersion;
#endif
#ifdef USE_RETROREFLECTION
	uniform float retroreflectivity;
#endif
#ifdef USE_IRIDESCENCE
	uniform float iridescence;
	uniform float iridescenceIOR;
	uniform float iridescenceThicknessMinimum;
	uniform float iridescenceThicknessMaximum;
#endif
#ifdef USE_SHEEN
	uniform vec3 sheenColor;
	uniform float sheenRoughness;
	#ifdef USE_SHEEN_COLORMAP
		uniform sampler2D sheenColorMap;
	#endif
	#ifdef USE_SHEEN_ROUGHNESSMAP
		uniform sampler2D sheenRoughnessMap;
	#endif
#endif
#ifdef USE_ANISOTROPY
	uniform vec2 anisotropyVector;
	#ifdef USE_ANISOTROPYMAP
		uniform sampler2D anisotropyMap;
	#endif
#endif
varying vec3 vViewPosition;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <iridescence_fragment>
#include <envmap_common_pars_fragment>
#include <envmap_physical_pars_fragment>
#include <fog_pars_fragment>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_physical_pars_fragment>
#include <transmission_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <clearcoat_pars_fragment>
#include <iridescence_pars_fragment>
#include <roughnessmap_pars_fragment>
#include <metalnessmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <roughnessmap_fragment>
	#include <metalnessmap_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <clearcoat_normal_fragment_begin>
	#include <clearcoat_normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_physical_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 totalDiffuse = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse;
	vec3 totalSpecular = reflectedLight.directSpecular + reflectedLight.indirectSpecular;
	#include <transmission_fragment>
	vec3 outgoingLight = totalDiffuse + totalSpecular + totalEmissiveRadiance;
	#ifdef USE_SHEEN
 
		outgoingLight = outgoingLight + sheenSpecularDirect + sheenSpecularIndirect;
 
 	#endif
	#ifdef USE_CLEARCOAT
		float dotNVcc = saturate( dot( geometryClearcoatNormal, geometryViewDir ) );
		vec3 Fcc = F_Schlick( material.clearcoatF0, material.clearcoatF90, dotNVcc );
		outgoingLight = outgoingLight * ( 1.0 - material.clearcoat * Fcc ) + ( clearcoatSpecularDirect + clearcoatSpecularIndirect ) * material.clearcoat;
	#endif
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,meshtoon_vert:`#define TOON
varying vec3 vViewPosition;
#include <common>
#include <batching_pars_vertex>
#include <uv_pars_vertex>
#include <displacementmap_pars_vertex>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <normal_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <shadowmap_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <normal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <displacementmap_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	vViewPosition = - mvPosition.xyz;
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,meshtoon_frag:`#define TOON
uniform vec3 diffuse;
uniform vec3 emissive;
uniform float opacity;
#include <common>
#include <dithering_pars_fragment>
#include <color_pars_fragment>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <aomap_pars_fragment>
#include <lightmap_pars_fragment>
#include <emissivemap_pars_fragment>
#include <gradientmap_pars_fragment>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <normal_pars_fragment>
#include <lights_toon_pars_fragment>
#include <shadowmap_pars_fragment>
#include <bumpmap_pars_fragment>
#include <normalmap_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	ReflectedLight reflectedLight = ReflectedLight( vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ), vec3( 0.0 ) );
	vec3 totalEmissiveRadiance = emissive;
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <color_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	#include <normal_fragment_begin>
	#include <normal_fragment_maps>
	#include <emissivemap_fragment>
	#include <lights_toon_fragment>
	#include <lights_fragment_begin>
	#include <lights_fragment_maps>
	#include <lights_fragment_end>
	#include <aomap_fragment>
	vec3 outgoingLight = reflectedLight.directDiffuse + reflectedLight.indirectDiffuse + totalEmissiveRadiance;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
	#include <dithering_fragment>
}`,points_vert:`uniform float size;
uniform float scale;
#include <common>
#include <color_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
#ifdef USE_POINTS_UV
	varying vec2 vUv;
	uniform mat3 uvTransform;
#endif
void main() {
	#ifdef USE_POINTS_UV
		vUv = ( uvTransform * vec3( uv, 1 ) ).xy;
	#endif
	#include <color_vertex>
	#include <morphinstance_vertex>
	#include <morphcolor_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <project_vertex>
	gl_PointSize = size;
	#ifdef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) gl_PointSize *= ( scale / - mvPosition.z );
	#endif
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <worldpos_vertex>
	#include <fog_vertex>
}`,points_frag:`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <color_pars_fragment>
#include <map_particle_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_particle_fragment>
	#include <color_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,shadow_vert:`#include <common>
#include <batching_pars_vertex>
#include <fog_pars_vertex>
#include <morphtarget_pars_vertex>
#include <skinning_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <shadowmap_pars_vertex>
void main() {
	#include <batching_vertex>
	#include <beginnormal_vertex>
	#include <morphinstance_vertex>
	#include <morphnormal_vertex>
	#include <skinbase_vertex>
	#include <skinnormal_vertex>
	#include <defaultnormal_vertex>
	#include <begin_vertex>
	#include <morphtarget_vertex>
	#include <skinning_vertex>
	#include <project_vertex>
	#include <logdepthbuf_vertex>
	#include <worldpos_vertex>
	#include <shadowmap_vertex>
	#include <fog_vertex>
}`,shadow_frag:`uniform vec3 color;
uniform float opacity;
#include <common>
#include <fog_pars_fragment>
#include <bsdfs>
#include <lights_pars_begin>
#include <logdepthbuf_pars_fragment>
#include <shadowmap_pars_fragment>
#include <shadowmask_pars_fragment>
void main() {
	#include <logdepthbuf_fragment>
	gl_FragColor = vec4( color, opacity * ( 1.0 - getShadowMask() ) );
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
	#include <premultiplied_alpha_fragment>
}`,sprite_vert:`uniform float rotation;
uniform vec2 center;
#include <common>
#include <uv_pars_vertex>
#include <fog_pars_vertex>
#include <logdepthbuf_pars_vertex>
#include <clipping_planes_pars_vertex>
void main() {
	#include <uv_vertex>
	vec4 mvPosition = modelViewMatrix[ 3 ];
	vec2 scale = vec2( length( modelMatrix[ 0 ].xyz ), length( modelMatrix[ 1 ].xyz ) );
	#ifndef USE_SIZEATTENUATION
		bool isPerspective = isPerspectiveMatrix( projectionMatrix );
		if ( isPerspective ) scale *= - mvPosition.z;
	#endif
	vec2 alignedPosition = ( position.xy - ( center - vec2( 0.5 ) ) ) * scale;
	vec2 rotatedPosition;
	rotatedPosition.x = cos( rotation ) * alignedPosition.x - sin( rotation ) * alignedPosition.y;
	rotatedPosition.y = sin( rotation ) * alignedPosition.x + cos( rotation ) * alignedPosition.y;
	mvPosition.xy += rotatedPosition;
	gl_Position = projectionMatrix * mvPosition;
	#include <logdepthbuf_vertex>
	#include <clipping_planes_vertex>
	#include <fog_vertex>
}`,sprite_frag:`uniform vec3 diffuse;
uniform float opacity;
#include <common>
#include <uv_pars_fragment>
#include <map_pars_fragment>
#include <alphamap_pars_fragment>
#include <alphatest_pars_fragment>
#include <alphahash_pars_fragment>
#include <fog_pars_fragment>
#include <logdepthbuf_pars_fragment>
#include <clipping_planes_pars_fragment>
void main() {
	vec4 diffuseColor = vec4( diffuse, opacity );
	#include <clipping_planes_fragment>
	vec3 outgoingLight = vec3( 0.0 );
	#include <logdepthbuf_fragment>
	#include <map_fragment>
	#include <alphamap_fragment>
	#include <alphatest_fragment>
	#include <alphahash_fragment>
	outgoingLight = diffuseColor.rgb;
	#include <opaque_fragment>
	#include <tonemapping_fragment>
	#include <colorspace_fragment>
	#include <fog_fragment>
}`},Z={common:{diffuse:{value:new W(16777215)},opacity:{value:1},map:{value:null},mapTransform:{value:new Lt},alphaMap:{value:null},alphaMapTransform:{value:new Lt},alphaTest:{value:0}},specularmap:{specularMap:{value:null},specularMapTransform:{value:new Lt}},envmap:{envMap:{value:null},envMapRotation:{value:new Lt},reflectivity:{value:1},ior:{value:1.5},refractionRatio:{value:.98},dfgLUT:{value:null}},aomap:{aoMap:{value:null},aoMapIntensity:{value:1},aoMapTransform:{value:new Lt}},lightmap:{lightMap:{value:null},lightMapIntensity:{value:1},lightMapTransform:{value:new Lt}},bumpmap:{bumpMap:{value:null},bumpMapTransform:{value:new Lt},bumpScale:{value:1}},normalmap:{normalMap:{value:null},normalMapTransform:{value:new Lt},normalScale:{value:new B(1,1)}},displacementmap:{displacementMap:{value:null},displacementMapTransform:{value:new Lt},displacementScale:{value:1},displacementBias:{value:0}},emissivemap:{emissiveMap:{value:null},emissiveMapTransform:{value:new Lt}},metalnessmap:{metalnessMap:{value:null},metalnessMapTransform:{value:new Lt}},roughnessmap:{roughnessMap:{value:null},roughnessMapTransform:{value:new Lt}},gradientmap:{gradientMap:{value:null}},fog:{fogDensity:{value:25e-5},fogNear:{value:1},fogFar:{value:2e3},fogColor:{value:new W(16777215)}},lights:{ambientLightColor:{value:[]},lightProbe:{value:[]},sunLights:{value:[],properties:{direction:{},color:{}}},sunLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},sunShadowMatrix:{value:[]},sunShadowCascade:{value:[]},directionalLights:{value:[],properties:{direction:{},color:{}}},directionalLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},directionalShadowMatrix:{value:[]},spotLights:{value:[],properties:{color:{},position:{},direction:{},distance:{},coneCos:{},penumbraCos:{},decay:{}}},spotLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{}}},spotLightMap:{value:[]},spotLightMatrix:{value:[]},pointLights:{value:[],properties:{color:{},position:{},decay:{},distance:{}}},pointLightShadows:{value:[],properties:{shadowIntensity:1,shadowBias:{},shadowNormalBias:{},shadowRadius:{},shadowMapSize:{},shadowCameraNear:{},shadowCameraFar:{}}},pointShadowMatrix:{value:[]},hemisphereLights:{value:[],properties:{direction:{},skyColor:{},groundColor:{}}},rectAreaLights:{value:[],properties:{color:{},position:{},width:{},height:{}}},ltc_1:{value:null},ltc_2:{value:null},probesSH:{value:[]},probesMin:{value:[]},probesMax:{value:[]},probesResolution:{value:[]}},points:{diffuse:{value:new W(16777215)},opacity:{value:1},size:{value:1},scale:{value:1},map:{value:null},alphaMap:{value:null},alphaMapTransform:{value:new Lt},alphaTest:{value:0},uvTransform:{value:new Lt}},sprite:{diffuse:{value:new W(16777215)},opacity:{value:1},center:{value:new B(.5,.5)},rotation:{value:0},map:{value:null},mapTransform:{value:new Lt},alphaMap:{value:null},alphaMapTransform:{value:new Lt},alphaTest:{value:0}}},jc={basic:{uniforms:Uo([Z.common,Z.specularmap,Z.envmap,Z.aomap,Z.lightmap,Z.fog]),vertexShader:Ac.meshbasic_vert,fragmentShader:Ac.meshbasic_frag},lambert:{uniforms:Uo([Z.common,Z.specularmap,Z.envmap,Z.aomap,Z.lightmap,Z.emissivemap,Z.bumpmap,Z.normalmap,Z.displacementmap,Z.fog,Z.lights,{emissive:{value:new W(0)},envMapIntensity:{value:1}}]),vertexShader:Ac.meshlambert_vert,fragmentShader:Ac.meshlambert_frag},phong:{uniforms:Uo([Z.common,Z.specularmap,Z.envmap,Z.aomap,Z.lightmap,Z.emissivemap,Z.bumpmap,Z.normalmap,Z.displacementmap,Z.fog,Z.lights,{emissive:{value:new W(0)},specular:{value:new W(1118481)},shininess:{value:30},envMapIntensity:{value:1}}]),vertexShader:Ac.meshphong_vert,fragmentShader:Ac.meshphong_frag},standard:{uniforms:Uo([Z.common,Z.envmap,Z.aomap,Z.lightmap,Z.emissivemap,Z.bumpmap,Z.normalmap,Z.displacementmap,Z.roughnessmap,Z.metalnessmap,Z.fog,Z.lights,{emissive:{value:new W(0)},roughness:{value:1},metalness:{value:0},envMapIntensity:{value:1}}]),vertexShader:Ac.meshphysical_vert,fragmentShader:Ac.meshphysical_frag},toon:{uniforms:Uo([Z.common,Z.aomap,Z.lightmap,Z.emissivemap,Z.bumpmap,Z.normalmap,Z.displacementmap,Z.gradientmap,Z.fog,Z.lights,{emissive:{value:new W(0)}}]),vertexShader:Ac.meshtoon_vert,fragmentShader:Ac.meshtoon_frag},matcap:{uniforms:Uo([Z.common,Z.bumpmap,Z.normalmap,Z.displacementmap,Z.fog,{matcap:{value:null}}]),vertexShader:Ac.meshmatcap_vert,fragmentShader:Ac.meshmatcap_frag},points:{uniforms:Uo([Z.points,Z.fog]),vertexShader:Ac.points_vert,fragmentShader:Ac.points_frag},dashed:{uniforms:Uo([Z.common,Z.fog,{scale:{value:1},dashSize:{value:1},totalSize:{value:2}}]),vertexShader:Ac.linedashed_vert,fragmentShader:Ac.linedashed_frag},depth:{uniforms:Uo([Z.common,Z.displacementmap]),vertexShader:Ac.depth_vert,fragmentShader:Ac.depth_frag},normal:{uniforms:Uo([Z.common,Z.bumpmap,Z.normalmap,Z.displacementmap,{opacity:{value:1}}]),vertexShader:Ac.meshnormal_vert,fragmentShader:Ac.meshnormal_frag},sprite:{uniforms:Uo([Z.sprite,Z.fog]),vertexShader:Ac.sprite_vert,fragmentShader:Ac.sprite_frag},background:{uniforms:{uvTransform:{value:new Lt},t2D:{value:null},backgroundIntensity:{value:1}},vertexShader:Ac.background_vert,fragmentShader:Ac.background_frag},backgroundCube:{uniforms:{envMap:{value:null},backgroundBlurriness:{value:0},backgroundIntensity:{value:1},backgroundRotation:{value:new Lt}},vertexShader:Ac.backgroundCube_vert,fragmentShader:Ac.backgroundCube_frag},cube:{uniforms:{tCube:{value:null},tFlip:{value:-1},opacity:{value:1}},vertexShader:Ac.cube_vert,fragmentShader:Ac.cube_frag},equirect:{uniforms:{tEquirect:{value:null}},vertexShader:Ac.equirect_vert,fragmentShader:Ac.equirect_frag},distance:{uniforms:Uo([Z.common,Z.displacementmap,{referencePosition:{value:new V},nearDistance:{value:1},farDistance:{value:1e3}}]),vertexShader:Ac.distance_vert,fragmentShader:Ac.distance_frag},shadow:{uniforms:Uo([Z.lights,Z.fog,{color:{value:new W(0)},opacity:{value:1}}]),vertexShader:Ac.shadow_vert,fragmentShader:Ac.shadow_frag}};jc.physical={uniforms:Uo([jc.standard.uniforms,{clearcoat:{value:0},clearcoatMap:{value:null},clearcoatMapTransform:{value:new Lt},clearcoatNormalMap:{value:null},clearcoatNormalMapTransform:{value:new Lt},clearcoatNormalScale:{value:new B(1,1)},clearcoatRoughness:{value:0},clearcoatRoughnessMap:{value:null},clearcoatRoughnessMapTransform:{value:new Lt},diffuseRoughness:{value:0},diffuseRoughnessMap:{value:null},diffuseRoughnessMapTransform:{value:new Lt},dispersion:{value:0},retroreflectivity:{value:0},iridescence:{value:0},iridescenceMap:{value:null},iridescenceMapTransform:{value:new Lt},iridescenceIOR:{value:1.3},iridescenceThicknessMinimum:{value:100},iridescenceThicknessMaximum:{value:400},iridescenceThicknessMap:{value:null},iridescenceThicknessMapTransform:{value:new Lt},sheen:{value:0},sheenColor:{value:new W(0)},sheenColorMap:{value:null},sheenColorMapTransform:{value:new Lt},sheenRoughness:{value:1},sheenRoughnessMap:{value:null},sheenRoughnessMapTransform:{value:new Lt},transmission:{value:0},transmissionMap:{value:null},transmissionMapTransform:{value:new Lt},transmissionSamplerSize:{value:new B},transmissionSamplerMap:{value:null},thickness:{value:0},thicknessMap:{value:null},thicknessMapTransform:{value:new Lt},attenuationDistance:{value:0},attenuationColor:{value:new W(0)},specularColor:{value:new W(1,1,1)},specularColorMap:{value:null},specularColorMapTransform:{value:new Lt},specularIntensity:{value:1},specularIntensityMap:{value:null},specularIntensityMapTransform:{value:new Lt},anisotropyVector:{value:new B},anisotropyMap:{value:null},anisotropyMapTransform:{value:new Lt}}]),vertexShader:Ac.meshphysical_vert,fragmentShader:Ac.meshphysical_frag};var Mc={r:0,b:0,g:0},Nc=new H,Pc=new Lt;Pc.set(-1,0,0,0,1,0,0,0,1);function Fc(e,t,n,r,i,a){let o=new W(0),s=i===!0?0:1,c,l,u=null,d=0,f=null;function p(e){let n=e.isScene===!0?e.background:null;if(n&&n.isTexture){let r=e.backgroundBlurriness>0;n=t.get(n,r)}return n}function m(t){let r=!1,i=p(t);i===null?g(o,s):i&&i.isColor&&(g(i,1),r=!0);let c=e.xr.getEnvironmentBlendMode();c===`additive`?n.buffers.color.setClear(0,0,0,1,a):c===`alpha-blend`&&n.buffers.color.setClear(0,0,0,0,a),(e.autoClear||r)&&(n.buffers.depth.setTest(!0),n.buffers.depth.setMask(!0),n.buffers.color.setMask(!0),e.clear(e.autoClearColor,e.autoClearDepth,e.autoClearStencil))}function h(t,n){let i=p(n);i&&i.isCubeTexture?(l===void 0&&(l=new q(new J(1,1,1),new Xo({name:`BackgroundCubeMaterial`,uniforms:Ho(jc.backgroundCube.uniforms),vertexShader:jc.backgroundCube.vertexShader,fragmentShader:jc.backgroundCube.fragmentShader,side:1,depthTest:!1,depthWrite:!1,fog:!1,allowOverride:!1})),l.geometry.deleteAttribute(`normal`),l.geometry.deleteAttribute(`uv`),l.onBeforeRender=function(e,t,n){this.matrixWorld.copyPosition(n.matrixWorld)},Object.defineProperty(l.material,"envMap",{get:function(){return this.uniforms.envMap.value}}),r.update(l)),l.material.uniforms.envMap.value=i,l.material.uniforms.backgroundBlurriness.value=n.backgroundBlurriness,l.material.uniforms.backgroundIntensity.value=n.backgroundIntensity,l.material.uniforms.backgroundRotation.value.setFromMatrix4(Nc.makeRotationFromEuler(n.backgroundRotation)).transpose(),i.isRenderTargetTexture===!1&&l.material.uniforms.backgroundRotation.value.premultiply(Pc),l.material.toneMapped=Ht.getTransfer(i.colorSpace)!==Ge,(u!==i||d!==i.version||f!==e.toneMapping)&&(l.material.needsUpdate=!0,u=i,d=i.version,f=e.toneMapping),l.layers.enableAll(),t.unshift(l,l.geometry,l.material,0,0,null)):i&&i.isTexture&&(c===void 0&&(c=new q(new zo(2,2),new Xo({name:`BackgroundMaterial`,uniforms:Ho(jc.background.uniforms),vertexShader:jc.background.vertexShader,fragmentShader:jc.background.fragmentShader,side:0,depthTest:!1,depthWrite:!1,fog:!1,allowOverride:!1})),c.geometry.deleteAttribute(`normal`),Object.defineProperty(c.material,"map",{get:function(){return this.uniforms.t2D.value}}),r.update(c)),c.material.uniforms.t2D.value=i,c.material.uniforms.backgroundIntensity.value=n.backgroundIntensity,c.material.toneMapped=Ht.getTransfer(i.colorSpace)!==Ge,i.matrixAutoUpdate===!0&&i.updateMatrix(),c.material.uniforms.uvTransform.value.copy(i.matrix),(u!==i||d!==i.version||f!==e.toneMapping)&&(c.material.needsUpdate=!0,u=i,d=i.version,f=e.toneMapping),c.layers.enableAll(),t.unshift(c,c.geometry,c.material,0,0,null))}function g(t,r){t.getRGB(Mc,Ko(e)),n.buffers.color.setClear(Mc.r,Mc.g,Mc.b,r,a)}function _(){l!==void 0&&(l.geometry.dispose(),l.material.dispose(),l=void 0),c!==void 0&&(c.geometry.dispose(),c.material.dispose(),c=void 0)}return{getClearColor:function(){return o},setClearColor:function(e,t=1){o.set(e),s=t,g(o,s)},getClearAlpha:function(){return s},setClearAlpha:function(e){s=e,g(o,s)},render:m,addToRenderList:h,dispose:_}}function Ic(e,t){let n=e.getParameter(e.MAX_VERTEX_ATTRIBS),r={},i=f(null),a=i,o=!1;function s(n,r,i,s,c){let u=!1,f=d(n,s,i,r);a!==f&&(a=f,l(a.object)),u=p(n,s,i,c),u&&m(n,s,i,c),c!==null&&t.update(c,e.ELEMENT_ARRAY_BUFFER),(u||o)&&(o=!1,b(n,r,i,s),c!==null&&e.bindBuffer(e.ELEMENT_ARRAY_BUFFER,t.get(c).buffer))}function c(){return e.createVertexArray()}function l(t){return e.bindVertexArray(t)}function u(t){return e.deleteVertexArray(t)}function d(e,t,n,i){let a=i.wireframe===!0,o=r[t.id];o===void 0&&(o={},r[t.id]=o);let s=e.isInstancedMesh===!0?e.id:0,l=o[s];l===void 0&&(l={},o[s]=l);let u=l[n.id];u===void 0&&(u={},l[n.id]=u);let d=u[a];return d===void 0&&(d=f(c()),u[a]=d),d}function f(e){let t=[],r=[],i=[];for(let e=0;e<n;e++)t[e]=0,r[e]=0,i[e]=0;return{geometry:null,program:null,wireframe:!1,newAttributes:t,enabledAttributes:r,attributeDivisors:i,object:e,attributes:{},index:null}}function p(e,t,n,r){let i=a.attributes,o=t.attributes,s=0,c=n.getAttributes();for(let t in c)if(c[t].location>=0){let n=i[t],r=o[t];if(r===void 0&&(t===`instanceMatrix`&&e.instanceMatrix&&(r=e.instanceMatrix),t===`instanceColor`&&e.instanceColor&&(r=e.instanceColor)),n===void 0||n.attribute!==r||r&&n.data!==r.data)return!0;s++}return a.attributesNum!==s||a.index!==r}function m(e,t,n,r){let i={},o=t.attributes,s=0,c=n.getAttributes();for(let t in c)if(c[t].location>=0){let n=o[t];n===void 0&&(t===`instanceMatrix`&&e.instanceMatrix&&(n=e.instanceMatrix),t===`instanceColor`&&e.instanceColor&&(n=e.instanceColor));let r={};r.attribute=n,n&&n.data&&(r.data=n.data),i[t]=r,s++}a.attributes=i,a.attributesNum=s,a.index=r}function h(){let e=a.newAttributes;for(let t=0,n=e.length;t<n;t++)e[t]=0}function g(e){_(e,0)}function _(t,n){let r=a.newAttributes,i=a.enabledAttributes,o=a.attributeDivisors;r[t]=1,i[t]===0&&(e.enableVertexAttribArray(t),i[t]=1),o[t]!==n&&(e.vertexAttribDivisor(t,n),o[t]=n)}function v(){let t=a.newAttributes,n=a.enabledAttributes;for(let r=0,i=n.length;r<i;r++)n[r]!==t[r]&&(e.disableVertexAttribArray(r),n[r]=0)}function y(t,n,r,i,a,o,s){s===!0?e.vertexAttribIPointer(t,n,r,a,o):e.vertexAttribPointer(t,n,r,i,a,o)}function b(n,r,i,a){h();let o=a.attributes,s=i.getAttributes(),c=r.defaultAttributeValues;for(let r in s){let i=s[r];if(i.location>=0){let s=o[r];if(s===void 0&&(r===`instanceMatrix`&&n.instanceMatrix&&(s=n.instanceMatrix),r===`instanceColor`&&n.instanceColor&&(s=n.instanceColor)),s!==void 0){let r=s.normalized,o=s.itemSize,c=t.get(s);if(c===void 0)continue;let l=c.buffer,u=c.type,d=c.bytesPerElement,f=u===e.INT||u===e.UNSIGNED_INT||s.gpuType===1013;if(s.isInterleavedBufferAttribute){let t=s.data,c=t.isInterleavedBuffer===!0?t.stride:t.itemSize,p=s.offset;if(t.isInstancedInterleavedBuffer||t.isInstancedBufferAttribute){for(let e=0;e<i.locationSize;e++)_(i.location+e,t.meshPerAttribute);n.isInstancedMesh!==!0&&a._maxInstanceCount===void 0&&(a._maxInstanceCount=t.meshPerAttribute*t.count)}else for(let e=0;e<i.locationSize;e++)g(i.location+e);e.bindBuffer(e.ARRAY_BUFFER,l);for(let e=0;e<i.locationSize;e++)y(i.location+e,o/i.locationSize,u,r,c*d,(p+o/i.locationSize*e)*d,f)}else{if(s.isInstancedBufferAttribute){for(let e=0;e<i.locationSize;e++)_(i.location+e,s.meshPerAttribute);n.isInstancedMesh!==!0&&a._maxInstanceCount===void 0&&(a._maxInstanceCount=s.meshPerAttribute*s.count)}else for(let e=0;e<i.locationSize;e++)g(i.location+e);e.bindBuffer(e.ARRAY_BUFFER,l);for(let e=0;e<i.locationSize;e++)y(i.location+e,o/i.locationSize,u,r,o*d,o/i.locationSize*e*d,f)}}else if(c!==void 0){let t=c[r];if(t!==void 0)switch(t.length){case 2:e.vertexAttrib2fv(i.location,t);break;case 3:e.vertexAttrib3fv(i.location,t);break;case 4:e.vertexAttrib4fv(i.location,t);break;default:e.vertexAttrib1fv(i.location,t)}}}}v()}function x(){T();for(let e in r){let t=r[e];for(let e in t){let n=t[e];for(let e in n){let t=n[e];for(let e in t)u(t[e].object),delete t[e];delete n[e]}}delete r[e]}}function S(e){if(r[e.id]===void 0)return;let t=r[e.id];for(let e in t){let n=t[e];for(let e in n){let t=n[e];for(let e in t)u(t[e].object),delete t[e];delete n[e]}}delete r[e.id]}function C(e){for(let t in r){let n=r[t];for(let t in n){let r=n[t];if(r[e.id]===void 0)continue;let i=r[e.id];for(let e in i)u(i[e].object),delete i[e];delete r[e.id]}}}function w(e){for(let t in r){let n=r[t],i=e.isInstancedMesh===!0?e.id:0,a=n[i];if(a!==void 0){for(let e in a){let t=a[e];for(let e in t)u(t[e].object),delete t[e];delete a[e]}delete n[i],Object.keys(n).length===0&&delete r[t]}}}function T(){E(),o=!0,a!==i&&(a=i,l(a.object))}function E(){i.geometry=null,i.program=null,i.wireframe=!1}return{setup:s,reset:T,resetDefaultState:E,dispose:x,releaseStatesOfGeometry:S,releaseStatesOfObject:w,releaseStatesOfProgram:C,initAttributes:h,enableAttribute:g,disableUnusedAttributes:v}}function Lc(e,t,n){let r;function i(e){r=e}function a(t,i){e.drawArrays(r,t,i),n.update(i,r,1)}function o(t,i,a){a!==0&&(e.drawArraysInstanced(r,t,i,a),n.update(i,r,a))}function s(e,i,a){if(a===0)return;t.get(`WEBGL_multi_draw`).multiDrawArraysWEBGL(r,e,0,i,0,a);let o=0;for(let e=0;e<a;e++)o+=i[e];n.update(o,r,1)}this.setMode=i,this.render=a,this.renderInstances=o,this.renderMultiDraw=s}function Rc(e,t,n,r){let i;function a(){if(i!==void 0)return i;if(t.has(`EXT_texture_filter_anisotropic`)===!0){let n=t.get(`EXT_texture_filter_anisotropic`);i=e.getParameter(n.MAX_TEXTURE_MAX_ANISOTROPY_EXT)}else i=0;return i}function o(t){return t===1023||r.convert(t)===e.getParameter(e.IMPLEMENTATION_COLOR_READ_FORMAT)}function s(n){let i=n===1016&&(t.has(`EXT_color_buffer_half_float`)||t.has(`EXT_color_buffer_float`));return!(n!==1009&&n!==1015&&!i&&r.convert(n)!==e.getParameter(e.IMPLEMENTATION_COLOR_READ_TYPE))}function c(t){if(t===`highp`){if(e.getShaderPrecisionFormat(e.VERTEX_SHADER,e.HIGH_FLOAT).precision>0&&e.getShaderPrecisionFormat(e.FRAGMENT_SHADER,e.HIGH_FLOAT).precision>0)return`highp`;t=`mediump`}return t===`mediump`&&e.getShaderPrecisionFormat(e.VERTEX_SHADER,e.MEDIUM_FLOAT).precision>0&&e.getShaderPrecisionFormat(e.FRAGMENT_SHADER,e.MEDIUM_FLOAT).precision>0?`mediump`:`lowp`}let l=n.precision===void 0?`highp`:n.precision,u=c(l);u!==l&&(L(`WebGLRenderer:`,l,`not supported, using`,u,`instead.`),l=u);let d=n.reversedDepthBuffer===!0&&t.has(`EXT_clip_control`),f=n.logarithmicDepthBuffer===!0&&d===!1;n.reversedDepthBuffer===!0&&d===!1&&L(`WebGLRenderer: Unable to use reversed depth buffer due to missing EXT_clip_control extension. Fallback to default depth buffer.`),n.logarithmicDepthBuffer===!0&&d===!0&&L(`WebGLRenderer: Logarithmic depth buffer is ignored when reversed depth buffer is enabled.`);let p=e.getParameter(e.MAX_TEXTURE_IMAGE_UNITS),m=e.getParameter(e.MAX_VERTEX_TEXTURE_IMAGE_UNITS),h=e.getParameter(e.MAX_TEXTURE_SIZE),g=e.getParameter(e.MAX_CUBE_MAP_TEXTURE_SIZE),_=e.getParameter(e.MAX_VERTEX_ATTRIBS),v=e.getParameter(e.MAX_VERTEX_UNIFORM_VECTORS),y=e.getParameter(e.MAX_VARYING_VECTORS),b=e.getParameter(e.MAX_FRAGMENT_UNIFORM_VECTORS),x=e.getParameter(e.MAX_SAMPLES),S=e.getParameter(e.SAMPLES);return{isWebGL2:!0,getMaxAnisotropy:a,getMaxPrecision:c,textureFormatReadable:o,textureTypeReadable:s,precision:l,logarithmicDepthBuffer:f,reversedDepthBuffer:d,maxTextures:p,maxVertexTextures:m,maxTextureSize:h,maxCubemapSize:g,maxAttributes:_,maxVertexUniforms:v,maxVaryings:y,maxFragmentUniforms:b,maxSamples:x,samples:S}}function zc(e){let t=this,n=null,r=0,i=!1,a=!1,o=new Gr,s=new Lt,c={value:null,needsUpdate:!1};this.uniform=c,this.numPlanes=0,this.numIntersection=0,this.init=function(e,t){let n=e.length!==0||t||r!==0||i;return i=t,r=e.length,n},this.beginShadows=function(){a=!0,u(null)},this.endShadows=function(){a=!1},this.setGlobalState=function(e,t){n=u(e,t,0)},this.setState=function(t,o,s){let d=t.clippingPlanes,f=t.clipIntersection,p=t.clipShadows,m=e.get(t);if(!i||d===null||d.length===0||a&&!p)a?u(null):l();else{let e=a?0:r,t=e*4,i=m.clippingState||null;c.value=i,i=u(d,o,t,s);for(let e=0;e!==t;++e)i[e]=n[e];m.clippingState=i,this.numIntersection=f?this.numPlanes:0,this.numPlanes+=e}};function l(){c.value!==n&&(c.value=n,c.needsUpdate=r>0),t.numPlanes=r,t.numIntersection=0}function u(e,n,r,i){let a=e===null?0:e.length,l=null;if(a!==0){if(l=c.value,i!==!0||l===null){let t=r+a*4,i=n.matrixWorldInverse;s.getNormalMatrix(i),(l===null||l.length<t)&&(l=new Float32Array(t));for(let t=0,n=r;t!==a;++t,n+=4)o.copy(e[t]).applyMatrix4(i,s),o.normal.toArray(l,n),l[n+3]=o.constant}c.value=l,c.needsUpdate=!0}return t.numPlanes=a,t.numIntersection=0,l}}var Bc=class extends tn{constructor(e=1,t={}){super(e,e,t),this.isWebGLCubeRenderTarget=!0;let n={width:e,height:e,depth:1},r=[n,n,n,n,n,n];this.texture=new ua(r),this._setTextureOptions(t),this.texture.isRenderTargetTexture=!0}fromEquirectangularTexture(e,t){this.texture.type=t.type,this.texture.colorSpace=t.colorSpace,this.texture.generateMipmaps=t.generateMipmaps,this.texture.minFilter=t.minFilter,this.texture.magFilter=t.magFilter;let n={uniforms:{tEquirect:{value:null}},vertexShader:`

				varying vec3 vWorldDirection;

				vec3 transformDirection( in vec3 dir, in mat4 matrix ) {

					return normalize( ( matrix * vec4( dir, 0.0 ) ).xyz );

				}

				void main() {

					vWorldDirection = transformDirection( position, modelMatrix );

					#include <begin_vertex>
					#include <project_vertex>

				}
			`,fragmentShader:`

				uniform sampler2D tEquirect;

				varying vec3 vWorldDirection;

				#include <common>

				void main() {

					vec3 direction = normalize( vWorldDirection );

					vec2 sampleUV = equirectUv( direction );

					gl_FragColor = texture2D( tEquirect, sampleUV );

				}
			`},r=new J(5,5,5),i=new Xo({name:`CubemapFromEquirect`,uniforms:Ho(n.uniforms),vertexShader:n.vertexShader,fragmentShader:n.fragmentShader,side:1,blending:0});i.uniforms.tEquirect.value=t;let a=new q(r,i),o=t.minFilter;return t.minFilter===1008&&(t.minFilter=s),new fc(1,10,this).update(e,a),t.minFilter=o,a.geometry.dispose(),a.material.dispose(),this}clear(e,t=!0,n=!0,r=!0){let i=e.getRenderTarget();for(let i=0;i<6;i++)e.setRenderTarget(this,i),e.clear(t,n,r);e.setRenderTarget(i)}},Vc=256,Hc=3,Uc=20,Wc=256,Gc=16,Kc=3,qc=new V,Jc=new W,Yc=class e{constructor(e){this._renderer=e,this._cubeSize=0,this._sourceTarget=null,this._cubeCamera=new fc(1,10,null),this._boxMesh=new q(new J(5,5,5),null),this._cubemapMaterial=null,this._equirectMaterial=null,this._blurMaterial=null,this._ggxMaterial=null,this._integrationMaterial=null}fromScene(e,t=0,n=.1,r=100,i={}){let{size:a=256,position:o=qc}=i,s=this._renderer;this._setSize(a);let c=this._allocateTarget(),l=this._getSourceTarget(!0);t>0&&(l.texture.mipmapsAutoUpdate=!1);let u=s.autoClear,d=s.autoClearColor,f=s.autoClearDepth,p=s.autoClearStencil,m=e.background;s.autoClear=!0,s.autoClearColor=!0,s.autoClearDepth=!0,s.autoClearStencil=!0,m===null&&(e.background=s.getClearColor(Jc));let h=new fc(n,r,l);return h.position.copy(o),h.update(s,e),s.autoClear=u,s.autoClearColor=d,s.autoClearDepth=f,s.autoClearStencil=p,e.background=m,t>0&&(l.texture.mipmapsAutoUpdate=!0,this._blur(c,t)),this._applyPMREM(c),c}fromEquirectangular(e,t=null){return this._fromTexture(e,t)}fromCubemap(e,t=null){return this._fromTexture(e,t)}compileCubemapShader(){this._cubemapMaterial===null&&(this._cubemapMaterial=nl(),this._compileMaterial(this._cubemapMaterial))}compileEquirectangularShader(){this._equirectMaterial===null&&(this._equirectMaterial=tl(),this._compileMaterial(this._equirectMaterial))}dispose(){this._sourceTarget!==null&&this._sourceTarget.dispose(),this._cubemapMaterial!==null&&this._cubemapMaterial.dispose(),this._equirectMaterial!==null&&this._equirectMaterial.dispose(),this._blurMaterial!==null&&this._blurMaterial.dispose(),this._ggxMaterial!==null&&this._ggxMaterial.dispose(),this._integrationMaterial!==null&&this._integrationMaterial.dispose(),this._boxMesh.geometry.dispose()}static lodToRoughness(e,t){return t>0?1-Math.sqrt(1-e/t):0}_setSize(e){this._cubeSize=Math.max(Vc,Ot(e))}_fromTexture(e,t){e.mapping===301||e.mapping===302?this._setSize(e.image.length===0?Vc:e.image[0].width||e.image[0].image.width):this._setSize(e.image.width/4);let n=t||this._allocateTarget();return this._textureToCubemap(e),this._applyPMREM(n),n}_allocateTarget(){let e=this._cubeSize,t=Xc(e,!1,!1),n=Math.log2(e)-Hc;for(let r=0;r<=n;r++)t.texture.mipmaps.push({width:e>>r,height:e>>r});return t.texture.name=`PMREM`,t.texture.isPMREMTexture=!0,t}_getSourceTarget(e=!1){let t=this._cubeSize,n=this._sourceTarget;return(n===null||n.width!==t||e&&n.depthBuffer===!1)&&(n!==null&&n.dispose(),this._sourceTarget=Xc(t,!0,e)),this._sourceTarget}_compileMaterial(e){this._boxMesh.material=e,this._renderer.compile(this._boxMesh,this._cubeCamera.children[0])}_renderCube(e,t,n){let r=this._boxMesh,i=this._cubeCamera;r.material=n,i.renderTarget=e,i.activeMipmapLevel=t;let a=e.width>>t;e.viewport.set(0,0,a,a),i.update(this._renderer,r),e.viewport.set(0,0,e.width,e.height)}_textureToCubemap(e){let t;e.mapping===301||e.mapping===302?(this._cubemapMaterial===null&&(this._cubemapMaterial=nl()),t=this._cubemapMaterial,t.uniforms.flipEnvMap.value=e.isRenderTargetTexture===!1?-1:1):(this._equirectMaterial===null&&(this._equirectMaterial=tl()),t=this._equirectMaterial),t.uniforms.envMap.value=e,this._renderCube(this._getSourceTarget(),0,t)}_applyPMREM(t){this._ggxMaterial===null&&(this._ggxMaterial=Qc(),this._integrationMaterial=$c());let n=this._cubeSize,r=t.texture.mipmaps.length-1,i=this._ggxMaterial.uniforms;i.envMap.value=this._sourceTarget.texture;let a=this._integrationMaterial.uniforms;a.envMap.value=this._sourceTarget.texture,a.sourceLod.value=Math.log2(n/Gc);for(let o=0;o<=r;o++){let s=e.lodToRoughness(o,r);if(o>r-Kc)a.roughness.value=s,this._renderCube(t,o,this._integrationMaterial);else{let e=s>0?Math.log2(n)+.5*Math.log2(6/(Wc*s**4))+.5:0;i.roughness.value=s,i.lodBias.value=e,this._renderCube(t,o,this._ggxMaterial)}}}_blur(e,t){this._blurMaterial===null&&(this._blurMaterial=el());let n=this._blurMaterial,r=n.uniforms,i=this._sourceTarget;r.sigma.value=Math.min(t,Math.PI)/Math.SQRT2,r.envMap.value=i.texture,this._renderCube(e,0,n),r.envMap.value=e.texture,this._renderCube(i,0,n)}};function Xc(e,t,n){return new Bc(e,{minFilter:l,generateMipmaps:t,type:_,colorSpace:Ue,depthBuffer:n})}function Zc(e,t,n){return new Xo({name:e,uniforms:t,vertexShader:Ac.cube_vert,fragmentShader:n,side:1,blending:0,depthTest:!1,depthWrite:!1})}function Qc(){return Zc(`PMREMGGXConvolution`,{envMap:{value:null},roughness:{value:0},lodBias:{value:0}},`

		#define GGX_SAMPLES ${Wc}u

		varying vec3 vWorldDirection;

		uniform samplerCube envMap;
		uniform float roughness;
		uniform float lodBias;

		#include <common>

		// Van der Corput radical inverse
		float radicalInverse_VdC( uint bits ) {

			bits = ( bits << 16u ) | ( bits >> 16u );
			bits = ( ( bits & 0x55555555u ) << 1u ) | ( ( bits & 0xAAAAAAAAu ) >> 1u );
			bits = ( ( bits & 0x33333333u ) << 2u ) | ( ( bits & 0xCCCCCCCCu ) >> 2u );
			bits = ( ( bits & 0x0F0F0F0Fu ) << 4u ) | ( ( bits & 0xF0F0F0F0u ) >> 4u );
			bits = ( ( bits & 0x00FF00FFu ) << 8u ) | ( ( bits & 0xFF00FF00u ) >> 8u );
			return float( bits ) * 2.3283064365386963e-10; // / 0x100000000

		}

		// Hammersley sequence
		vec2 hammersley( uint i, uint N ) {

			return vec2( float( i ) / float( N ), radicalInverse_VdC( i ) );

		}

		void main() {

			vec3 N = normalize( vWorldDirection );

			// For very low roughness, just sample the environment directly
			if ( roughness < 0.001 ) {

				gl_FragColor = vec4( textureLod( envMap, N, 0.0 ).rgb, 1.0 );
				return;

			}

			float alpha = roughness * roughness;
			float alpha2 = alpha * alpha;

			// Tangent space basis for VNDF sampling
			vec3 up = abs( N.z ) < 0.999 ? vec3( 0.0, 0.0, 1.0 ) : vec3( 1.0, 0.0, 0.0 );
			vec3 tangent = normalize( cross( up, N ) );
			vec3 bitangent = cross( N, tangent );

			vec3 prefilteredColor = vec3( 0.0 );
			float totalWeight = 0.0;

			for ( uint i = 0u; i < GGX_SAMPLES; i ++ ) {

				vec2 Xi = hammersley( i, GGX_SAMPLES );

				// With V = N, sample the reflected direction directly.
				float invQ = 1.0 / ( 1.0 - Xi.x + alpha2 * Xi.x );
				float NdotL = ( 1.0 - Xi.x - alpha2 * Xi.x ) * invQ;

				if ( NdotL > 0.0 ) {

					float phi = 2.0 * PI * Xi.y;
					float sinTheta = 2.0 * alpha * sqrt( Xi.x * ( 1.0 - Xi.x ) ) * invQ;
					vec3 L = N * NdotL + ( tangent * cos( phi ) + bitangent * sin( phi ) ) * sinTheta;

					// Match the source mip to the sample's solid angle. The terms
					// independent of the sample are precomputed in lodBias.
					float d = alpha2 * invQ;
					float lod = max( log2( d ) + lodBias, 0.0 );

					// Weight by NdotL for the split-sum approximation
					prefilteredColor += textureLod( envMap, L, lod ).rgb * NdotL;
					totalWeight += NdotL;

				}

			}

			gl_FragColor = vec4( prefilteredColor / totalWeight, 1.0 );

		}
	`)}function $c(){return Zc(`PMREMGGXIntegration`,{envMap:{value:null},roughness:{value:0},sourceLod:{value:0},sourceSize:{value:Gc}},`

		varying vec3 vWorldDirection;

		uniform samplerCube envMap;
		uniform float roughness;
		uniform float sourceLod;
		uniform int sourceSize;

		void main() {

			vec3 N = normalize( vWorldDirection );

			float alpha = roughness * roughness;
			float alpha2 = alpha * alpha;

			float texelSize = 2.0 / float( sourceSize );

			vec3 prefilteredColor = vec3( 0.0 );
			float totalWeight = 0.0;

			// Pair opposite texels: only the one in N's hemisphere contributes.
			for ( int face = 0; face < 3; face ++ ) {

				for ( int y = 0; y < sourceSize; y ++ ) {

					for ( int x = 0; x < sourceSize; x ++ ) {

						vec2 uv = ( vec2( x, y ) + 0.5 ) * texelSize - 1.0;
						vec3 texelDirection = face == 0 ? vec3( 1.0, uv ) : ( face == 1 ? vec3( uv.x, 1.0, uv.y ) : vec3( uv, 1.0 ) );

						float invDistance = inversesqrt( 1.0 + dot( uv, uv ) );
						float NdotL = dot( N, texelDirection );
						texelDirection *= NdotL < 0.0 ? - 1.0 : 1.0;
						NdotL = abs( NdotL ) * invDistance;

						// With V = N, NdotH squared is ( 1 + NdotL ) / 2. Common factors
						// in the GGX distribution and texel solid angle cancel when normalized.
						float d = 1.0 + alpha2 + ( alpha2 - 1.0 ) * NdotL;
						float weight = NdotL * invDistance * invDistance * invDistance / ( d * d );

						prefilteredColor += textureLod( envMap, texelDirection, sourceLod ).rgb * weight;
						totalWeight += weight;

					}

				}

			}

			gl_FragColor = vec4( prefilteredColor / totalWeight, 1.0 );

		}
	`)}function el(){return Zc(`PMREMSphericalGaussianBlur`,{envMap:{value:null},sigma:{value:0}},`

		#define SAMPLES ${Uc}
		#define GOLDEN_ANGLE 2.39996322973

		varying vec3 vWorldDirection;

		uniform samplerCube envMap;
		uniform float sigma;

		#include <common>

		void main() {

			vec3 outputDirection = normalize( vWorldDirection );

			vec3 up = abs( outputDirection.z ) < 0.999 ? vec3( 0.0, 0.0, 1.0 ) : vec3( 1.0, 0.0, 0.0 );
			vec3 tangent = normalize( cross( up, outputDirection ) );
			vec3 bitangent = cross( outputDirection, tangent );

			// Truncate the kernel at three standard deviations or at the antipode.
			float thetaMax = min( 3.0 * sigma, PI );
			float truncation = 1.0 - exp( - 0.5 * thetaMax * thetaMax / ( sigma * sigma ) );

			vec3 accumColor = vec3( 0.0 );
			float accumWeight = 0.0;

			for ( int i = 0; i < SAMPLES; i ++ ) {

				// Stratified inverse-CDF sampling of the Gaussian, placed on a golden-angle spiral.
				float stratum = ( float( i ) + 0.5 ) / float( SAMPLES );
				float theta = sigma * sqrt( - 2.0 * log( 1.0 - stratum * truncation ) );
				float phi = float( i ) * GOLDEN_ANGLE;

				vec3 offset = cos( phi ) * tangent + sin( phi ) * bitangent;
				vec3 sampleDirection = cos( theta ) * outputDirection + sin( theta ) * offset;

				// Correct the planar sample density to solid angle.
				float weight = sin( theta ) / theta;

				accumColor += weight * textureLod( envMap, sampleDirection, 0.0 ).rgb;
				accumWeight += weight;

			}

			gl_FragColor = vec4( accumColor / accumWeight, 1.0 );

		}
	`)}function tl(){return Zc(`PMREMEquirectangularToCubemap`,{envMap:{value:null}},`

		varying vec3 vWorldDirection;

		uniform sampler2D envMap;

		#include <common>

		void main() {

			// Average four subpixel samples to preserve small, bright features.
			vec3 direction = normalize( vWorldDirection );
			vec3 dx = dFdx( direction ) * 0.25;
			vec3 dy = dFdy( direction ) * 0.25;

			vec3 color = textureLod( envMap, equirectUv( normalize( direction - dx - dy ) ), 0.0 ).rgb;
			color += textureLod( envMap, equirectUv( normalize( direction + dx - dy ) ), 0.0 ).rgb;
			color += textureLod( envMap, equirectUv( normalize( direction - dx + dy ) ), 0.0 ).rgb;
			color += textureLod( envMap, equirectUv( normalize( direction + dx + dy ) ), 0.0 ).rgb;
			gl_FragColor = vec4( color * 0.25, 1.0 );

		}
	`)}function nl(){return Zc(`PMREMCubemapToCubemap`,{envMap:{value:null},flipEnvMap:{value:-1}},`

		varying vec3 vWorldDirection;

		uniform samplerCube envMap;
		uniform float flipEnvMap;

		void main() {

			gl_FragColor = vec4( textureCube( envMap, vec3( flipEnvMap * vWorldDirection.x, vWorldDirection.yz ) ).rgb, 1.0 );

		}
	`)}function rl(e){let t=new WeakMap,n=new WeakMap,r=null;function i(e,t=!1){return e==null?null:t?o(e):a(e)}function a(n){if(n&&n.isTexture){let r=n.mapping;if(r===303||r===304){if(t.has(n)){let e=t.get(n).texture;return s(e,n.mapping)}{let r=n.image;if(r&&r.height>0){let i=new Bc(r.height);return i.fromEquirectangularTexture(e,n),t.set(n,i),n.addEventListener(`dispose`,l),s(i.texture,n.mapping)}return null}}}return n}function o(t){if(t&&t.isTexture&&t.isPMREMTexture!==!0){let i=t.mapping,a=i===303||i===304,o=i===301||i===302;if(a||o){let i=n.get(t),s=i===void 0?0:i.texture.pmremVersion;if(t.isRenderTargetTexture&&t.pmremVersion!==s)return r===null&&(r=new Yc(e)),i=a?r.fromEquirectangular(t,i):r.fromCubemap(t,i),i.texture.pmremVersion=t.pmremVersion,n.set(t,i),i.texture;if(i!==void 0)return i.texture;{let s=t.image;return a&&s&&s.height>0||o&&s&&c(s)?(r===null&&(r=new Yc(e)),i=a?r.fromEquirectangular(t):r.fromCubemap(t),i.texture.pmremVersion=t.pmremVersion,n.set(t,i),t.addEventListener(`dispose`,u),i.texture):null}}}return t}function s(e,t){return t===303?e.mapping=301:t===304&&(e.mapping=302),e}function c(e){let t=0;for(let n=0;n<6;n++)e[n]!==void 0&&t++;return t===6}function l(e){let n=e.target;n.removeEventListener(`dispose`,l);let r=t.get(n);r!==void 0&&(t.delete(n),r.dispose())}function u(e){let t=e.target;t.removeEventListener(`dispose`,u);let r=n.get(t);r!==void 0&&(n.delete(t),r.dispose())}function d(){t=new WeakMap,n=new WeakMap,r!==null&&(r.dispose(),r=null)}return{get:i,dispose:d}}function il(e){let t={};function n(n){if(t[n]!==void 0)return t[n];let r=e.getExtension(n);return t[n]=r,r}return{has:function(e){return n(e)!==null},init:function(){n(`EXT_color_buffer_float`),n(`WEBGL_clip_cull_distance`),n(`OES_texture_float_linear`),n(`EXT_color_buffer_half_float`),n(`WEBGL_multisampled_render_to_texture`),n(`WEBGL_render_shared_exponent`)},get:function(e){let t=n(e);return t===null&&rt(`WebGLRenderer: `+e+` extension not supported.`),t}}}function al(e,t,n,r){let i={},a=new WeakMap,o=new FinalizationRegistry(e=>delete i[e]);function s(e){c(e.target)}function c(e){e.index!==null&&t.remove(e.index);for(let n in e.attributes)t.remove(e.attributes[n]);e.removeEventListener(`dispose`,s),delete i[e.id],o.unregister(e);let c=a.get(e);c&&(t.remove(c),a.delete(e)),r.releaseStatesOfGeometry(e),e.isInstancedBufferGeometry===!0&&delete e._maxInstanceCount,n.memory.geometries--}function l(e,t){return i[t.id]===void 0&&(t.addEventListener(`dispose`,s),i[t.id]=new WeakRef(t),o.register(t,t.id,t),n.memory.geometries++),t}function u(n){let r=n.attributes;for(let n in r)t.update(r[n],e.ARRAY_BUFFER)}function d(e){let n=e.index,r=e.attributes.position,i=0;if(r===void 0)return;let o=n===null?r.array.length/3-1:n.array.length,s=new(r.count>=65535?Tr:wr)(Math.ceil(o/3)*6,1),c=s.array;if(n!==null){let e=n.array;i=n.version;for(let t=0,n=0;t<o;t+=3){let r=e[t+0],i=e[t+1],a=e[t+2];c[n++]=r,c[n++]=i,c[n++]=i,c[n++]=a,c[n++]=a,c[n++]=r}}else{i=r.version;for(let e=0,t=0;e<o;e+=3){let n=e+0,r=e+1,i=e+2;c[t++]=n,c[t++]=r,c[t++]=r,c[t++]=i,c[t++]=i,c[t++]=n}}s.version=i;let l=a.get(e);l&&t.remove(l),a.set(e,s)}function f(e){let t=a.get(e);if(t){let n=e.index;n!==null&&t.version<n.version&&d(e)}else d(e);return a.get(e)}function p(){for(let e in i){let t=i[e].deref();t!==void 0&&c(t)}}return{get:l,update:u,getWireframeAttribute:f,dispose:p}}function ol(e,t,n){let r;function i(e){r=e}let a,o;function s(e){a=e.type,o=e.bytesPerElement}function c(t,i){e.drawElements(r,i,a,t*o),n.update(i,r,1)}function l(t,i,s){s!==0&&(e.drawElementsInstanced(r,i,a,t*o,s),n.update(i,r,s))}function u(e,i,o){if(o===0)return;t.get(`WEBGL_multi_draw`).multiDrawElementsWEBGL(r,i,0,a,e,0,o);let s=0;for(let e=0;e<o;e++)s+=i[e];n.update(s,r,1)}this.setMode=i,this.setIndex=s,this.render=c,this.renderInstances=l,this.renderMultiDraw=u}function sl(e){let t={geometries:0,textures:0},n={frame:0,calls:0,triangles:0,points:0,lines:0};function r(t,r,i){switch(n.calls++,r){case e.TRIANGLES:n.triangles+=t/3*i;break;case e.LINES:n.lines+=t/2*i;break;case e.LINE_STRIP:n.lines+=i*(t-1);break;case e.LINE_LOOP:n.lines+=i*t;break;case e.POINTS:n.points+=i*t;break;default:R(`WebGLInfo: Unknown draw mode:`,r)}}function i(){n.calls=0,n.triangles=0,n.points=0,n.lines=0}return{memory:t,render:n,programs:null,autoReset:!0,reset:i,update:r}}function cl(e,t,n){let r=new WeakMap,i=new $t;function a(a,o,s){let c=a.morphTargetInfluences,l=o.morphAttributes.position||o.morphAttributes.normal||o.morphAttributes.color,u=l===void 0?0:l.length,d=r.get(o);if(d===void 0||d.count!==u){d!==void 0&&d.texture.dispose();let e=o.morphAttributes.position!==void 0,n=o.morphAttributes.normal!==void 0,a=o.morphAttributes.color!==void 0,s=o.morphAttributes.position||[],c=o.morphAttributes.normal||[],l=o.morphAttributes.color||[],f=0;e===!0&&(f=1),n===!0&&(f=2),a===!0&&(f=3);let p=o.attributes.position.count*f,m=1;p>t.maxTextureSize&&(m=Math.ceil(p/t.maxTextureSize),p=t.maxTextureSize);let h=new Float32Array(p*m*4*u),_=new nn(h,p,m,u);_.type=g,_.needsUpdate=!0;let v=f*4;for(let t=0;t<u;t++){let r=s[t],o=c[t],u=l[t],d=p*m*4*t;for(let t=0;t<r.count;t++){let s=t*v;e===!0&&(i.fromBufferAttribute(r,t),h[d+s+0]=i.x,h[d+s+1]=i.y,h[d+s+2]=i.z,h[d+s+3]=0),n===!0&&(i.fromBufferAttribute(o,t),h[d+s+4]=i.x,h[d+s+5]=i.y,h[d+s+6]=i.z,h[d+s+7]=0),a===!0&&(i.fromBufferAttribute(u,t),h[d+s+8]=i.x,h[d+s+9]=i.y,h[d+s+10]=i.z,h[d+s+11]=u.itemSize===4?i.w:1)}}d={count:u,texture:_,size:new B(p,m)},r.set(o,d);function y(){_.dispose(),r.delete(o),o.removeEventListener(`dispose`,y)}o.addEventListener(`dispose`,y)}if(a.isInstancedMesh===!0&&a.morphTexture!==null)s.getUniforms().setValue(e,`morphTexture`,a.morphTexture,n);else{let t=0;for(let e=0;e<c.length;e++)t+=c[e];let n=o.morphTargetsRelative?1:1-t;s.getUniforms().setValue(e,`morphTargetBaseInfluence`,n),s.getUniforms().setValue(e,`morphTargetInfluences`,c)}s.getUniforms().setValue(e,`morphTargetsTexture`,d.texture,n),s.getUniforms().setValue(e,`morphTargetsTextureSize`,d.size)}return{update:a}}function ll(e,t,n,r,i){let a=new WeakMap;function o(r){let o=i.render.frame,s=r.geometry,l=t.get(r,s);if(a.get(l)!==o&&(t.update(l),a.set(l,o)),r.isInstancedMesh&&(r.hasEventListener(`dispose`,c)===!1&&r.addEventListener(`dispose`,c),a.get(r)!==o&&(n.update(r.instanceMatrix,e.ARRAY_BUFFER),r.instanceColor!==null&&n.update(r.instanceColor,e.ARRAY_BUFFER),a.set(r,o))),r.isSkinnedMesh){let e=r.skeleton;a.get(e)!==o&&(e.update(),a.set(e,o))}return l}function s(){a=new WeakMap}function c(e){let t=e.target;t.removeEventListener(`dispose`,c),r.releaseStatesOfObject(t),n.remove(t.instanceMatrix),t.instanceColor!==null&&n.remove(t.instanceColor)}return{update:o,dispose:s}}var ul={1:`LINEAR_TONE_MAPPING`,2:`REINHARD_TONE_MAPPING`,3:`CINEON_TONE_MAPPING`,4:`ACES_FILMIC_TONE_MAPPING`,6:`AGX_TONE_MAPPING`,7:`NEUTRAL_TONE_MAPPING`,5:`CUSTOM_TONE_MAPPING`};function dl(e,t,n,r,i,a){let o=new tn(t,n,{type:e,depthBuffer:i,stencilBuffer:a,samples:r?4:0,storeMultisampledDepthBuffer:!1,storeMultisampledStencilBuffer:!1,resolveDepthBuffer:!1,resolveStencilBuffer:!1}),s=null,c=null,l=null,u=new Lr;u.setAttribute(`position`,new K([-1,3,0,-1,-1,0,3,-1,0],3)),u.setAttribute(`uv`,new K([0,2,0,0,2,0],2));let d=new Zo({uniforms:{tDiffuse:{value:null}},vertexShader:`
			precision highp float;

			uniform mat4 modelViewMatrix;
			uniform mat4 projectionMatrix;

			attribute vec3 position;
			attribute vec2 uv;

			varying vec2 vUv;

			void main() {
				vUv = uv;
				gl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 );
			}`,fragmentShader:`
			precision highp float;

			uniform sampler2D tDiffuse;

			varying vec2 vUv;

			#include <tonemapping_pars_fragment>
			#include <colorspace_pars_fragment>

			void main() {
				gl_FragColor = texture2D( tDiffuse, vUv );

				#ifdef LINEAR_TONE_MAPPING
					gl_FragColor.rgb = LinearToneMapping( gl_FragColor.rgb );
				#elif defined( REINHARD_TONE_MAPPING )
					gl_FragColor.rgb = ReinhardToneMapping( gl_FragColor.rgb );
				#elif defined( CINEON_TONE_MAPPING )
					gl_FragColor.rgb = CineonToneMapping( gl_FragColor.rgb );
				#elif defined( ACES_FILMIC_TONE_MAPPING )
					gl_FragColor.rgb = ACESFilmicToneMapping( gl_FragColor.rgb );
				#elif defined( AGX_TONE_MAPPING )
					gl_FragColor.rgb = AgXToneMapping( gl_FragColor.rgb );
				#elif defined( NEUTRAL_TONE_MAPPING )
					gl_FragColor.rgb = NeutralToneMapping( gl_FragColor.rgb );
				#elif defined( CUSTOM_TONE_MAPPING )
					gl_FragColor.rgb = CustomToneMapping( gl_FragColor.rgb );
				#endif

				#ifdef SRGB_TRANSFER
					gl_FragColor = sRGBTransferOETF( gl_FragColor );
				#endif
			}`,depthTest:!1,depthWrite:!1}),f=new q(u,d),p=new rc(-1,1,1,-1,0,1),m=null,h=null,g=!1,v,y=null,x=[],S=!1;this.setSize=function(e,t){o.setSize(e,t),s!==null&&s.setSize(e,t),c!==null&&c.setSize(e,t);for(let n=0;n<x.length;n++){let r=x[n];r.setSize&&r.setSize(e,t)}},this.setEffects=function(e){x=e,S=x.length>0&&x[0].isRenderPass===!0;let t=o.width,n=o.height;x.length>0&&s===null&&(s=new tn(t,n,{type:_,depthBuffer:!1,stencilBuffer:!1}),c=new tn(t,n,{type:_,depthBuffer:!1,stencilBuffer:!1}));let r=i===!0&&x.some(e=>e.needsDepthTexture===!0);r!==(o.depthTexture!==null)&&(r===!0&&l===null&&(l=new fa(t,n),a===!0&&(l.format=D,l.type=b)),o.dispose(),o.depthTexture=r?l:null,o.resolveDepthBuffer=r,o.storeMultisampledDepthBuffer=r);for(let e=0;e<x.length;e++){let i=x[e];i.setSize&&i.setSize(t,n),r&&i.needsDepthTexture===!0&&i.setDepthTexture&&i.setDepthTexture(l)}},this.begin=function(e,t){if(g||e.toneMapping===0&&x.length===0)return!1;if(y=t,t!==null){let e=t.width,n=t.height;(o.width!==e||o.height!==n)&&this.setSize(e,n)}return S===!1&&e.setRenderTarget(o),v=e.toneMapping,e.toneMapping=0,!0},this.hasRenderPass=function(){return S},this.end=function(e,t){e.toneMapping=v,g=!0;let n=o,r=s;for(let i=0;i<x.length;i++){let a=x[i];a.enabled!==!1&&(a.render(e,r,n,t),a.needsSwap!==!1&&(n=r,r=r===s?c:s))}if(m!==e.outputColorSpace||h!==e.toneMapping){m=e.outputColorSpace,h=e.toneMapping,d.defines={},Ht.getTransfer(m)===`srgb`&&(d.defines.SRGB_TRANSFER=``);let t=ul[h];t&&(d.defines[t]=``),d.needsUpdate=!0}d.uniforms.tDiffuse.value=n.texture,e.setRenderTarget(y),e.render(f,p),y=null,g=!1},this.isCompositing=function(){return g},this.dispose=function(){o.dispose(),s!==null&&s.dispose(),c!==null&&c.dispose(),u.dispose(),d.dispose()}}var fl=new Qt,pl=new fa(1,1),ml=new pa(1),hl=new nn,gl=new rn,_l=new ua,vl=[],yl=[],bl=new Float32Array(16),xl=new Float32Array(9),Sl=new Float32Array(4);function Cl(e,t,n){let r=e[0];if(r<=0||r>0)return e;let i=t*n,a=vl[i];if(a===void 0&&(a=new Float32Array(i),vl[i]=a),t!==0){r.toArray(a,0);for(let r=1,i=0;r!==t;++r)i+=n,e[r].toArray(a,i)}return a}function wl(e,t){if(e.length!==t.length)return!1;for(let n=0,r=e.length;n<r;n++)if(e[n]!==t[n])return!1;return!0}function Tl(e,t){for(let n=0,r=t.length;n<r;n++)e[n]=t[n]}function El(e,t){let n=yl[t];n===void 0&&(n=new Int32Array(t),yl[t]=n);for(let r=0;r!==t;++r)n[r]=e.allocateTextureUnit();return n}function Dl(e,t){let n=this.cache;n[0]!==t&&(e.uniform1f(this.addr,t),n[0]=t)}function Ol(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y)&&(e.uniform2f(this.addr,t.x,t.y),n[0]=t.x,n[1]=t.y);else{if(wl(n,t))return;e.uniform2fv(this.addr,t),Tl(n,t)}}function kl(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z)&&(e.uniform3f(this.addr,t.x,t.y,t.z),n[0]=t.x,n[1]=t.y,n[2]=t.z);else if(t.r!==void 0)(n[0]!==t.r||n[1]!==t.g||n[2]!==t.b)&&(e.uniform3f(this.addr,t.r,t.g,t.b),n[0]=t.r,n[1]=t.g,n[2]=t.b);else{if(wl(n,t))return;e.uniform3fv(this.addr,t),Tl(n,t)}}function Al(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z||n[3]!==t.w)&&(e.uniform4f(this.addr,t.x,t.y,t.z,t.w),n[0]=t.x,n[1]=t.y,n[2]=t.z,n[3]=t.w);else{if(wl(n,t))return;e.uniform4fv(this.addr,t),Tl(n,t)}}function jl(e,t){let n=this.cache,r=t.elements;if(r===void 0){if(wl(n,t))return;e.uniformMatrix2fv(this.addr,!1,t),Tl(n,t)}else{if(wl(n,r))return;Sl.set(r),e.uniformMatrix2fv(this.addr,!1,Sl),Tl(n,r)}}function Ml(e,t){let n=this.cache,r=t.elements;if(r===void 0){if(wl(n,t))return;e.uniformMatrix3fv(this.addr,!1,t),Tl(n,t)}else{if(wl(n,r))return;xl.set(r),e.uniformMatrix3fv(this.addr,!1,xl),Tl(n,r)}}function Nl(e,t){let n=this.cache,r=t.elements;if(r===void 0){if(wl(n,t))return;e.uniformMatrix4fv(this.addr,!1,t),Tl(n,t)}else{if(wl(n,r))return;bl.set(r),e.uniformMatrix4fv(this.addr,!1,bl),Tl(n,r)}}function Pl(e,t){let n=this.cache;n[0]!==t&&(e.uniform1i(this.addr,t),n[0]=t)}function Fl(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y)&&(e.uniform2i(this.addr,t.x,t.y),n[0]=t.x,n[1]=t.y);else{if(wl(n,t))return;e.uniform2iv(this.addr,t),Tl(n,t)}}function Il(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z)&&(e.uniform3i(this.addr,t.x,t.y,t.z),n[0]=t.x,n[1]=t.y,n[2]=t.z);else{if(wl(n,t))return;e.uniform3iv(this.addr,t),Tl(n,t)}}function Ll(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z||n[3]!==t.w)&&(e.uniform4i(this.addr,t.x,t.y,t.z,t.w),n[0]=t.x,n[1]=t.y,n[2]=t.z,n[3]=t.w);else{if(wl(n,t))return;e.uniform4iv(this.addr,t),Tl(n,t)}}function Rl(e,t){let n=this.cache;n[0]!==t&&(e.uniform1ui(this.addr,t),n[0]=t)}function zl(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y)&&(e.uniform2ui(this.addr,t.x,t.y),n[0]=t.x,n[1]=t.y);else{if(wl(n,t))return;e.uniform2uiv(this.addr,t),Tl(n,t)}}function Bl(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z)&&(e.uniform3ui(this.addr,t.x,t.y,t.z),n[0]=t.x,n[1]=t.y,n[2]=t.z);else{if(wl(n,t))return;e.uniform3uiv(this.addr,t),Tl(n,t)}}function Vl(e,t){let n=this.cache;if(t.x!==void 0)(n[0]!==t.x||n[1]!==t.y||n[2]!==t.z||n[3]!==t.w)&&(e.uniform4ui(this.addr,t.x,t.y,t.z,t.w),n[0]=t.x,n[1]=t.y,n[2]=t.z,n[3]=t.w);else{if(wl(n,t))return;e.uniform4uiv(this.addr,t),Tl(n,t)}}function Hl(e){return e.version===0&&(e.compareFunction=519,e.needsUpdate=!0),e}function Ul(e,t,n){let r=this.cache,i=n.allocateTextureUnit();r[0]!==i&&(e.uniform1i(this.addr,i),r[0]=i);let a;a=this.type===e.SAMPLER_2D_SHADOW?Hl(pl):fl,n.setTexture2D(t||a,i)}function Wl(e,t,n){let r=this.cache,i=n.allocateTextureUnit();r[0]!==i&&(e.uniform1i(this.addr,i),r[0]=i),n.setTexture3D(t||gl,i)}function Gl(e,t,n){let r=this.cache,i=n.allocateTextureUnit();r[0]!==i&&(e.uniform1i(this.addr,i),r[0]=i);let a;a=this.type===e.SAMPLER_CUBE_SHADOW?Hl(ml):_l,n.setTextureCube(t||a,i)}function Kl(e,t,n){let r=this.cache,i=n.allocateTextureUnit();r[0]!==i&&(e.uniform1i(this.addr,i),r[0]=i),n.setTexture2DArray(t||hl,i)}function ql(e){switch(e){case 5126:return Dl;case 35664:return Ol;case 35665:return kl;case 35666:return Al;case 35674:return jl;case 35675:return Ml;case 35676:return Nl;case 5124:case 35670:return Pl;case 35667:case 35671:return Fl;case 35668:case 35672:return Il;case 35669:case 35673:return Ll;case 5125:return Rl;case 36294:return zl;case 36295:return Bl;case 36296:return Vl;case 35678:case 36198:case 36298:case 36306:case 35682:return Ul;case 35679:case 36299:case 36307:return Wl;case 35680:case 36300:case 36308:case 36293:return Gl;case 36289:case 36303:case 36311:case 36292:return Kl}}function Jl(e,t){e.uniform1fv(this.addr,t)}function Yl(e,t){let n=Cl(t,this.size,2);e.uniform2fv(this.addr,n)}function Xl(e,t){let n=Cl(t,this.size,3);e.uniform3fv(this.addr,n)}function Zl(e,t){let n=Cl(t,this.size,4);e.uniform4fv(this.addr,n)}function Ql(e,t){let n=Cl(t,this.size,4);e.uniformMatrix2fv(this.addr,!1,n)}function $l(e,t){let n=Cl(t,this.size,9);e.uniformMatrix3fv(this.addr,!1,n)}function eu(e,t){let n=Cl(t,this.size,16);e.uniformMatrix4fv(this.addr,!1,n)}function tu(e,t){e.uniform1iv(this.addr,t)}function nu(e,t){e.uniform2iv(this.addr,t)}function ru(e,t){e.uniform3iv(this.addr,t)}function iu(e,t){e.uniform4iv(this.addr,t)}function au(e,t){e.uniform1uiv(this.addr,t)}function ou(e,t){e.uniform2uiv(this.addr,t)}function su(e,t){e.uniform3uiv(this.addr,t)}function cu(e,t){e.uniform4uiv(this.addr,t)}function lu(e,t,n){let r=this.cache,i=t.length,a=El(n,i);wl(r,a)||(e.uniform1iv(this.addr,a),Tl(r,a));let o;o=this.type===e.SAMPLER_2D_SHADOW?Hl(pl):fl;for(let e=0;e!==i;++e)n.setTexture2D(t[e]||o,a[e])}function uu(e,t,n){let r=this.cache,i=t.length,a=El(n,i);wl(r,a)||(e.uniform1iv(this.addr,a),Tl(r,a));for(let e=0;e!==i;++e)n.setTexture3D(t[e]||gl,a[e])}function du(e,t,n){let r=this.cache,i=t.length,a=El(n,i);wl(r,a)||(e.uniform1iv(this.addr,a),Tl(r,a));let o;o=this.type===e.SAMPLER_CUBE_SHADOW?Hl(ml):_l;for(let e=0;e!==i;++e)n.setTextureCube(t[e]||o,a[e])}function fu(e,t,n){let r=this.cache,i=t.length,a=El(n,i);wl(r,a)||(e.uniform1iv(this.addr,a),Tl(r,a));for(let e=0;e!==i;++e)n.setTexture2DArray(t[e]||hl,a[e])}function pu(e){switch(e){case 5126:return Jl;case 35664:return Yl;case 35665:return Xl;case 35666:return Zl;case 35674:return Ql;case 35675:return $l;case 35676:return eu;case 5124:case 35670:return tu;case 35667:case 35671:return nu;case 35668:case 35672:return ru;case 35669:case 35673:return iu;case 5125:return au;case 36294:return ou;case 36295:return su;case 36296:return cu;case 35678:case 36198:case 36298:case 36306:case 35682:return lu;case 35679:case 36299:case 36307:return uu;case 35680:case 36300:case 36308:case 36293:return du;case 36289:case 36303:case 36311:case 36292:return fu}}var mu=class{constructor(e,t,n){this.id=e,this.addr=n,this.cache=[],this.type=t.type,this.setValue=ql(t.type)}},hu=class{constructor(e,t,n){this.id=e,this.addr=n,this.cache=[],this.type=t.type,this.size=t.size,this.setValue=pu(t.type)}},gu=class{constructor(e){this.id=e,this.seq=[],this.map={}}setValue(e,t,n){let r=this.seq;for(let i=0,a=r.length;i!==a;++i){let a=r[i];a.setValue(e,t[a.id],n)}}},_u=/(\w+)(\])?(\[|\.)?/g;function vu(e,t){e.seq.push(t),e.map[t.id]=t}function yu(e,t,n){let r=e.name,i=r.length;for(_u.lastIndex=0;;){let a=_u.exec(r),o=_u.lastIndex,s=a[1],c=a[2]===`]`,l=a[3];if(c&&(s|=0),l===void 0||l===`[`&&o+2===i){vu(n,l===void 0?new mu(s,e,t):new hu(s,e,t));break}{let e=n.map[s];e===void 0&&(e=new gu(s),vu(n,e)),n=e}}}var bu=class{constructor(e,t){this.seq=[],this.map={};let n=e.getProgramParameter(t,e.ACTIVE_UNIFORMS);for(let r=0;r<n;++r){let n=e.getActiveUniform(t,r);yu(n,e.getUniformLocation(t,n.name),this)}let r=[],i=[];for(let t of this.seq)t.type===e.SAMPLER_2D_SHADOW||t.type===e.SAMPLER_CUBE_SHADOW||t.type===e.SAMPLER_2D_ARRAY_SHADOW?r.push(t):i.push(t);r.length>0&&(this.seq=r.concat(i))}setValue(e,t,n,r){let i=this.map[t];i!==void 0&&i.setValue(e,n,r)}setOptional(e,t,n){let r=t[n];r!==void 0&&this.setValue(e,n,r)}static upload(e,t,n,r){for(let i=0,a=t.length;i!==a;++i){let a=t[i],o=n[a.id];o.needsUpdate!==!1&&a.setValue(e,o.value,r)}}static seqWithValue(e,t){let n=[];for(let r=0,i=e.length;r!==i;++r){let i=e[r];i.id in t&&n.push(i)}return n}};function xu(e,t,n){let r=e.createShader(t);return e.shaderSource(r,n),e.compileShader(r),r}var Su=37297,Cu=0;function wu(e,t){let n=e.split(`
`),r=[],i=Math.max(t-6,0),a=Math.min(t+6,n.length);for(let e=i;e<a;e++){let i=e+1;r.push(`${i===t?`>`:` `} ${i}: ${n[e]}`)}return r.join(`
`)}var Tu=new Lt;function Eu(e){Ht._getMatrix(Tu,Ht.workingColorSpace,e);let t=`mat3( ${Tu.elements.map(e=>e.toFixed(4))} )`;switch(Ht.getTransfer(e)){case We:return[t,`LinearTransferOETF`];case Ge:return[t,`sRGBTransferOETF`];default:return L(`WebGLProgram: Unsupported color space: `,e),[t,`LinearTransferOETF`]}}function Du(e,t,n){let r=e.getShaderParameter(t,e.COMPILE_STATUS),i=(e.getShaderInfoLog(t)||``).trim();if(r&&i===``)return``;let a=/ERROR: 0:(\d+)/.exec(i);if(a){let r=parseInt(a[1]);return n.toUpperCase()+`

`+i+`

`+wu(e.getShaderSource(t),r)}return i}function Ou(e,t){let n=Eu(t);return[`vec4 ${e}( vec4 value ) {`,`	return ${n[1]}( vec4( ${n[0]} * value.rgb, value.a ) );`,`}`].join(`
`)}var ku={1:`Linear`,2:`Reinhard`,3:`Cineon`,4:`ACESFilmic`,6:`AgX`,7:`Neutral`,5:`Custom`};function Au(e,t){let n=ku[t];return n===void 0?(L(`WebGLProgram: Unsupported toneMapping:`,t),`vec3 `+e+`( vec3 color ) { return LinearToneMapping( color ); }`):`vec3 `+e+`( vec3 color ) { return `+n+`ToneMapping( color ); }`}var ju=new V;function Mu(){return Ht.getLuminanceCoefficients(ju),[`float luminance( const in vec3 rgb ) {`,`	const vec3 weights = vec3( ${ju.x.toFixed(4)}, ${ju.y.toFixed(4)}, ${ju.z.toFixed(4)} );`,`	return dot( weights, rgb );`,`}`].join(`
`)}function Nu(e){return[e.extensionClipCullDistance?`#extension GL_ANGLE_clip_cull_distance : require`:``,e.extensionMultiDraw?`#extension GL_ANGLE_multi_draw : require`:``].filter(Iu).join(`
`)}function Pu(e){let t=[];for(let n in e){let r=e[n];r!==!1&&t.push(`#define `+n+` `+r)}return t.join(`
`)}function Fu(e,t){let n={},r=e.getProgramParameter(t,e.ACTIVE_ATTRIBUTES);for(let i=0;i<r;i++){let r=e.getActiveAttrib(t,i),a=r.name,o=1;r.type===e.FLOAT_MAT2&&(o=2),r.type===e.FLOAT_MAT3&&(o=3),r.type===e.FLOAT_MAT4&&(o=4),n[a]={type:r.type,location:e.getAttribLocation(t,a),locationSize:o}}return n}function Iu(e){return e!==``}function Lu(e,t){let n=t.numSpotLightShadows+t.numSpotLightMaps-t.numSpotLightShadowsWithMaps;return e.replace(/NUM_SUN_LIGHTS/g,t.numSunLights).replace(/NUM_DIR_LIGHTS/g,t.numDirLights).replace(/NUM_SPOT_LIGHTS/g,t.numSpotLights).replace(/NUM_SPOT_LIGHT_MAPS/g,t.numSpotLightMaps).replace(/NUM_SPOT_LIGHT_COORDS/g,n).replace(/NUM_RECT_AREA_LIGHTS/g,t.numRectAreaLights).replace(/NUM_POINT_LIGHTS/g,t.numPointLights).replace(/NUM_HEMI_LIGHTS/g,t.numHemiLights).replace(/NUM_SUN_LIGHT_SHADOWS/g,t.numSunLightShadows).replace(/NUM_DIR_LIGHT_SHADOWS/g,t.numDirLightShadows).replace(/NUM_SPOT_LIGHT_SHADOWS_WITH_MAPS/g,t.numSpotLightShadowsWithMaps).replace(/NUM_SPOT_LIGHT_SHADOWS/g,t.numSpotLightShadows).replace(/NUM_POINT_LIGHT_SHADOWS/g,t.numPointLightShadows).replace(/NUM_LIGHT_PROBE_GRIDS/g,t.numLightProbeGrids)}function Ru(e,t){return e.replace(/NUM_CLIPPING_PLANES/g,t.numClippingPlanes).replace(/UNION_CLIPPING_PLANES/g,t.numClippingPlanes-t.numClipIntersection)}var zu=/^[ \t]*#include +<([\w\d./]+)>/gm;function Bu(e){return e.replace(zu,Vu)}function Vu(e,t){let n=Ac[t];if(n===void 0)throw Error(`THREE.WebGLProgram: Can not resolve #include <`+t+`>`);return Bu(n)}var Hu=/#pragma unroll_loop_start\s+for\s*\(\s*int\s+i\s*=\s*(\d+)\s*;\s*i\s*<\s*(\d+)\s*;\s*i\s*\+\+\s*\)\s*{([\s\S]+?)}\s+#pragma unroll_loop_end/g;function Uu(e){return e.replace(Hu,Wu)}function Wu(e,t,n,r){let i=``;for(let e=parseInt(t);e<parseInt(n);e++)i+=r.replace(/\[\s*i\s*\]/g,`[ `+e+` ]`).replace(/UNROLLED_LOOP_INDEX/g,e);return i}function Gu(e){let t=`precision ${e.precision} float;
	precision ${e.precision} int;
	precision ${e.precision} sampler2D;
	precision ${e.precision} samplerCube;
	precision ${e.precision} sampler3D;
	precision ${e.precision} sampler2DArray;
	precision ${e.precision} sampler2DShadow;
	precision ${e.precision} samplerCubeShadow;
	precision ${e.precision} sampler2DArrayShadow;
	precision ${e.precision} isampler2D;
	precision ${e.precision} isampler3D;
	precision ${e.precision} isamplerCube;
	precision ${e.precision} isampler2DArray;
	precision ${e.precision} usampler2D;
	precision ${e.precision} usampler3D;
	precision ${e.precision} usamplerCube;
	precision ${e.precision} usampler2DArray;
	`;return e.precision===`highp`?t+=`
#define HIGH_PRECISION`:e.precision===`mediump`?t+=`
#define MEDIUM_PRECISION`:e.precision===`lowp`&&(t+=`
#define LOW_PRECISION`),t}var Ku={1:`SHADOWMAP_TYPE_PCF`,3:`SHADOWMAP_TYPE_VSM`};function qu(e){return Ku[e.shadowMapType]||`SHADOWMAP_TYPE_BASIC`}var Ju={302:`ENVMAP_MODE_REFRACTION`};function Yu(e){return e.envMap===!1?`ENVMAP_MODE_REFLECTION`:Ju[e.envMapMode]||`ENVMAP_MODE_REFLECTION`}var Xu={0:`ENVMAP_BLENDING_MULTIPLY`,1:`ENVMAP_BLENDING_MIX`,2:`ENVMAP_BLENDING_ADD`};function Zu(e){return e.envMap===!1?`ENVMAP_BLENDING_NONE`:Xu[e.combine]||`ENVMAP_BLENDING_NONE`}function Qu(e,t,n,r){let i=e.getContext(),a=n.defines,o=n.vertexShader,s=n.fragmentShader,c=qu(n),l=n.envMapPMREM===!0?`ENVMAP_TYPE_PMREM`:`ENVMAP_TYPE_CUBE`,u=Yu(n),d=Zu(n),f=Nu(n),p=Pu(a),m=i.createProgram(),h,g,_=n.glslVersion?`#version `+n.glslVersion+`
`:``;n.isRawShaderMaterial?(h=[`#define SHADER_TYPE `+n.shaderType,`#define SHADER_NAME `+n.shaderName,p].filter(Iu).join(`
`),h.length>0&&(h+=`
`),g=[`#define SHADER_TYPE `+n.shaderType,`#define SHADER_NAME `+n.shaderName,p].filter(Iu).join(`
`),g.length>0&&(g+=`
`)):(h=[Gu(n),`#define SHADER_TYPE `+n.shaderType,`#define SHADER_NAME `+n.shaderName,p,n.extensionClipCullDistance?`#define USE_CLIP_DISTANCE`:``,n.batching?`#define USE_BATCHING`:``,n.batchingColor?`#define USE_BATCHING_COLOR`:``,n.instancing?`#define USE_INSTANCING`:``,n.instancingColor?`#define USE_INSTANCING_COLOR`:``,n.instancingMorph?`#define USE_INSTANCING_MORPH`:``,n.useFog&&n.fog?`#define USE_FOG`:``,n.useFog&&n.fogExp2?`#define FOG_EXP2`:``,n.map?`#define USE_MAP`:``,n.envMap?`#define USE_ENVMAP`:``,n.envMap?`#define `+u:``,n.lightMap?`#define USE_LIGHTMAP`:``,n.aoMap?`#define USE_AOMAP`:``,n.bumpMap?`#define USE_BUMPMAP`:``,n.normalMap?`#define USE_NORMALMAP`:``,n.normalMapObjectSpace?`#define USE_NORMALMAP_OBJECTSPACE`:``,n.normalMapTangentSpace?`#define USE_NORMALMAP_TANGENTSPACE`:``,n.displacementMap?`#define USE_DISPLACEMENTMAP`:``,n.emissiveMap?`#define USE_EMISSIVEMAP`:``,n.anisotropy?`#define USE_ANISOTROPY`:``,n.anisotropyMap?`#define USE_ANISOTROPYMAP`:``,n.clearcoatMap?`#define USE_CLEARCOATMAP`:``,n.clearcoatRoughnessMap?`#define USE_CLEARCOAT_ROUGHNESSMAP`:``,n.clearcoatNormalMap?`#define USE_CLEARCOAT_NORMALMAP`:``,n.diffuseRoughnessMap?`#define USE_DIFFUSE_ROUGHNESSMAP`:``,n.iridescenceMap?`#define USE_IRIDESCENCEMAP`:``,n.iridescenceThicknessMap?`#define USE_IRIDESCENCE_THICKNESSMAP`:``,n.specularMap?`#define USE_SPECULARMAP`:``,n.specularColorMap?`#define USE_SPECULAR_COLORMAP`:``,n.specularIntensityMap?`#define USE_SPECULAR_INTENSITYMAP`:``,n.roughnessMap?`#define USE_ROUGHNESSMAP`:``,n.metalnessMap?`#define USE_METALNESSMAP`:``,n.alphaMap?`#define USE_ALPHAMAP`:``,n.alphaHash?`#define USE_ALPHAHASH`:``,n.transmission?`#define USE_TRANSMISSION`:``,n.transmissionMap?`#define USE_TRANSMISSIONMAP`:``,n.thicknessMap?`#define USE_THICKNESSMAP`:``,n.sheenColorMap?`#define USE_SHEEN_COLORMAP`:``,n.sheenRoughnessMap?`#define USE_SHEEN_ROUGHNESSMAP`:``,n.mapUv?`#define MAP_UV `+n.mapUv:``,n.alphaMapUv?`#define ALPHAMAP_UV `+n.alphaMapUv:``,n.lightMapUv?`#define LIGHTMAP_UV `+n.lightMapUv:``,n.aoMapUv?`#define AOMAP_UV `+n.aoMapUv:``,n.emissiveMapUv?`#define EMISSIVEMAP_UV `+n.emissiveMapUv:``,n.bumpMapUv?`#define BUMPMAP_UV `+n.bumpMapUv:``,n.normalMapUv?`#define NORMALMAP_UV `+n.normalMapUv:``,n.displacementMapUv?`#define DISPLACEMENTMAP_UV `+n.displacementMapUv:``,n.metalnessMapUv?`#define METALNESSMAP_UV `+n.metalnessMapUv:``,n.roughnessMapUv?`#define ROUGHNESSMAP_UV `+n.roughnessMapUv:``,n.anisotropyMapUv?`#define ANISOTROPYMAP_UV `+n.anisotropyMapUv:``,n.clearcoatMapUv?`#define CLEARCOATMAP_UV `+n.clearcoatMapUv:``,n.clearcoatNormalMapUv?`#define CLEARCOAT_NORMALMAP_UV `+n.clearcoatNormalMapUv:``,n.clearcoatRoughnessMapUv?`#define CLEARCOAT_ROUGHNESSMAP_UV `+n.clearcoatRoughnessMapUv:``,n.diffuseRoughnessMapUv?`#define DIFFUSE_ROUGHNESSMAP_UV `+n.diffuseRoughnessMapUv:``,n.iridescenceMapUv?`#define IRIDESCENCEMAP_UV `+n.iridescenceMapUv:``,n.iridescenceThicknessMapUv?`#define IRIDESCENCE_THICKNESSMAP_UV `+n.iridescenceThicknessMapUv:``,n.sheenColorMapUv?`#define SHEEN_COLORMAP_UV `+n.sheenColorMapUv:``,n.sheenRoughnessMapUv?`#define SHEEN_ROUGHNESSMAP_UV `+n.sheenRoughnessMapUv:``,n.specularMapUv?`#define SPECULARMAP_UV `+n.specularMapUv:``,n.specularColorMapUv?`#define SPECULAR_COLORMAP_UV `+n.specularColorMapUv:``,n.specularIntensityMapUv?`#define SPECULAR_INTENSITYMAP_UV `+n.specularIntensityMapUv:``,n.transmissionMapUv?`#define TRANSMISSIONMAP_UV `+n.transmissionMapUv:``,n.thicknessMapUv?`#define THICKNESSMAP_UV `+n.thicknessMapUv:``,n.vertexTangents&&n.flatShading===!1?`#define USE_TANGENT`:``,n.vertexNormals?`#define HAS_NORMAL`:``,n.vertexColors?`#define USE_COLOR`:``,n.vertexAlphas?`#define USE_COLOR_ALPHA`:``,n.vertexUv1s?`#define USE_UV1`:``,n.vertexUv2s?`#define USE_UV2`:``,n.vertexUv3s?`#define USE_UV3`:``,n.pointsUvs?`#define USE_POINTS_UV`:``,n.flatShading?`#define FLAT_SHADED`:``,n.skinning?`#define USE_SKINNING`:``,n.morphTargets?`#define USE_MORPHTARGETS`:``,n.morphNormals&&n.flatShading===!1?`#define USE_MORPHNORMALS`:``,n.morphColors?`#define USE_MORPHCOLORS`:``,n.morphTargetsCount>0?`#define MORPHTARGETS_TEXTURE_STRIDE `+n.morphTextureStride:``,n.morphTargetsCount>0?`#define MORPHTARGETS_COUNT `+n.morphTargetsCount:``,n.doubleSided?`#define DOUBLE_SIDED`:``,n.flipSided?`#define FLIP_SIDED`:``,n.shadowMapEnabled?`#define USE_SHADOWMAP`:``,n.shadowMapEnabled?`#define `+c:``,n.sizeAttenuation?`#define USE_SIZEATTENUATION`:``,n.numLightProbes>0?`#define USE_LIGHT_PROBES`:``,n.logarithmicDepthBuffer?`#define USE_LOGARITHMIC_DEPTH_BUFFER`:``,n.reversedDepthBuffer?`#define USE_REVERSED_DEPTH_BUFFER`:``,`uniform mat4 modelMatrix;`,`uniform mat4 modelViewMatrix;`,`uniform mat4 projectionMatrix;`,`uniform mat4 viewMatrix;`,`uniform mat3 normalMatrix;`,`uniform vec3 cameraPosition;`,`uniform bool isOrthographic;`,`#ifdef USE_INSTANCING`,`	attribute mat4 instanceMatrix;`,`#endif`,`#ifdef USE_INSTANCING_COLOR`,`	attribute vec3 instanceColor;`,`#endif`,`#ifdef USE_INSTANCING_MORPH`,`	uniform sampler2D morphTexture;`,`#endif`,`attribute vec3 position;`,`attribute vec3 normal;`,`attribute vec2 uv;`,`#ifdef USE_UV1`,`	attribute vec2 uv1;`,`#endif`,`#ifdef USE_UV2`,`	attribute vec2 uv2;`,`#endif`,`#ifdef USE_UV3`,`	attribute vec2 uv3;`,`#endif`,`#ifdef USE_TANGENT`,`	attribute vec4 tangent;`,`#endif`,`#if defined( USE_COLOR_ALPHA )`,`	attribute vec4 color;`,`#elif defined( USE_COLOR )`,`	attribute vec3 color;`,`#endif`,`#ifdef USE_SKINNING`,`	attribute vec4 skinIndex;`,`	attribute vec4 skinWeight;`,`#endif`,`
`].filter(Iu).join(`
`),g=[Gu(n),`#define SHADER_TYPE `+n.shaderType,`#define SHADER_NAME `+n.shaderName,p,n.useFog&&n.fog?`#define USE_FOG`:``,n.useFog&&n.fogExp2?`#define FOG_EXP2`:``,n.alphaToCoverage?`#define ALPHA_TO_COVERAGE`:``,n.map?`#define USE_MAP`:``,n.matcap?`#define USE_MATCAP`:``,n.envMap?`#define USE_ENVMAP`:``,n.envMap?`#define `+l:``,n.envMap?`#define `+u:``,n.envMap?`#define `+d:``,n.envMapPMREM?`#define ENVMAP_MAX_LOD `+n.envMapMaxLod+`.0`:``,n.envMapPMREM?`#define ENVMAP_SIZE `+n.envMapSize+`.0`:``,n.lightMap?`#define USE_LIGHTMAP`:``,n.aoMap?`#define USE_AOMAP`:``,n.bumpMap?`#define USE_BUMPMAP`:``,n.normalMap?`#define USE_NORMALMAP`:``,n.normalMapObjectSpace?`#define USE_NORMALMAP_OBJECTSPACE`:``,n.normalMapTangentSpace?`#define USE_NORMALMAP_TANGENTSPACE`:``,n.packedNormalMap?`#define USE_PACKED_NORMALMAP`:``,n.emissiveMap?`#define USE_EMISSIVEMAP`:``,n.anisotropy?`#define USE_ANISOTROPY`:``,n.anisotropyMap?`#define USE_ANISOTROPYMAP`:``,n.clearcoat?`#define USE_CLEARCOAT`:``,n.clearcoatMap?`#define USE_CLEARCOATMAP`:``,n.clearcoatRoughnessMap?`#define USE_CLEARCOAT_ROUGHNESSMAP`:``,n.clearcoatNormalMap?`#define USE_CLEARCOAT_NORMALMAP`:``,n.diffuseRoughness?`#define USE_DIFFUSE_ROUGHNESS`:``,n.diffuseRoughnessMap?`#define USE_DIFFUSE_ROUGHNESSMAP`:``,n.dispersion?`#define USE_DISPERSION`:``,n.retroreflection?`#define USE_RETROREFLECTION`:``,n.iridescence?`#define USE_IRIDESCENCE`:``,n.iridescenceMap?`#define USE_IRIDESCENCEMAP`:``,n.iridescenceThicknessMap?`#define USE_IRIDESCENCE_THICKNESSMAP`:``,n.specularMap?`#define USE_SPECULARMAP`:``,n.specularColorMap?`#define USE_SPECULAR_COLORMAP`:``,n.specularIntensityMap?`#define USE_SPECULAR_INTENSITYMAP`:``,n.roughnessMap?`#define USE_ROUGHNESSMAP`:``,n.metalnessMap?`#define USE_METALNESSMAP`:``,n.alphaMap?`#define USE_ALPHAMAP`:``,n.alphaTest?`#define USE_ALPHATEST`:``,n.alphaHash?`#define USE_ALPHAHASH`:``,n.sheen?`#define USE_SHEEN`:``,n.sheenColorMap?`#define USE_SHEEN_COLORMAP`:``,n.sheenRoughnessMap?`#define USE_SHEEN_ROUGHNESSMAP`:``,n.transmission?`#define USE_TRANSMISSION`:``,n.transmissionMap?`#define USE_TRANSMISSIONMAP`:``,n.thicknessMap?`#define USE_THICKNESSMAP`:``,n.vertexTangents&&n.flatShading===!1?`#define USE_TANGENT`:``,n.vertexColors||n.instancingColor?`#define USE_COLOR`:``,n.vertexAlphas||n.batchingColor?`#define USE_COLOR_ALPHA`:``,n.vertexUv1s?`#define USE_UV1`:``,n.vertexUv2s?`#define USE_UV2`:``,n.vertexUv3s?`#define USE_UV3`:``,n.pointsUvs?`#define USE_POINTS_UV`:``,n.gradientMap?`#define USE_GRADIENTMAP`:``,n.flatShading?`#define FLAT_SHADED`:``,n.doubleSided?`#define DOUBLE_SIDED`:``,n.flipSided?`#define FLIP_SIDED`:``,n.shadowMapEnabled?`#define USE_SHADOWMAP`:``,n.shadowMapEnabled?`#define `+c:``,n.premultipliedAlpha?`#define PREMULTIPLIED_ALPHA`:``,n.numLightProbes>0?`#define USE_LIGHT_PROBES`:``,n.decodeVideoTexture?`#define DECODE_VIDEO_TEXTURE`:``,n.decodeVideoTextureEmissive?`#define DECODE_VIDEO_TEXTURE_EMISSIVE`:``,n.logarithmicDepthBuffer?`#define USE_LOGARITHMIC_DEPTH_BUFFER`:``,n.reversedDepthBuffer?`#define USE_REVERSED_DEPTH_BUFFER`:``,`uniform mat4 viewMatrix;`,`uniform vec3 cameraPosition;`,`uniform bool isOrthographic;`,n.toneMapping===0?``:`#define TONE_MAPPING`,n.toneMapping===0?``:Ac.tonemapping_pars_fragment,n.toneMapping===0?``:Au(`toneMapping`,n.toneMapping),n.dithering?`#define DITHERING`:``,n.opaque?`#define OPAQUE`:``,Ac.colorspace_pars_fragment,Ou(`linearToOutputTexel`,n.outputColorSpace),Mu(),n.useDepthPacking?`#define DEPTH_PACKING `+n.depthPacking:``,`
`].filter(Iu).join(`
`)),o=Bu(o),o=Lu(o,n),o=Ru(o,n),s=Bu(s),s=Lu(s,n),s=Ru(s,n),o=Uu(o),s=Uu(s),n.isRawShaderMaterial!==!0&&(_=`#version 300 es
`,h=[f,`#define attribute in`,`#define varying out`,`#define texture2D texture`].join(`
`)+`
`+h,g=[`#define varying in`,n.glslVersion===`300 es`?``:`layout(location = 0) out highp vec4 pc_fragColor;`,n.glslVersion===`300 es`?``:`#define gl_FragColor pc_fragColor`,`#define gl_FragDepthEXT gl_FragDepth`,`#define texture2D texture`,`#define textureCube texture`,`#define texture2DProj textureProj`,`#define texture2DLodEXT textureLod`,`#define texture2DProjLodEXT textureProjLod`,`#define textureCubeLodEXT textureLod`,`#define texture2DGradEXT textureGrad`,`#define texture2DProjGradEXT textureProjGrad`,`#define textureCubeGradEXT textureGrad`].join(`
`)+`
`+g);let v=_+h+o,y=_+g+s,b=xu(i,i.VERTEX_SHADER,v),x=xu(i,i.FRAGMENT_SHADER,y);i.attachShader(m,b),i.attachShader(m,x),n.index0AttributeName===void 0?n.hasPositionAttribute===!0&&i.bindAttribLocation(m,0,`position`):i.bindAttribLocation(m,0,n.index0AttributeName),i.linkProgram(m);function S(t){if(e.debug.checkShaderErrors){let n=i.getProgramInfoLog(m)||``,r=i.getShaderInfoLog(b)||``,a=i.getShaderInfoLog(x)||``,o=n.trim(),s=r.trim(),c=a.trim(),l=!0,u=!0;if(i.getProgramParameter(m,i.LINK_STATUS)===!1){if(l=!1,typeof e.debug.onShaderError==`function`)e.debug.onShaderError(i,m,b,x);else{let e=Du(i,b,`vertex`),n=Du(i,x,`fragment`);R(`WebGLProgram: Shader Error `+i.getError()+` - VALIDATE_STATUS `+i.getProgramParameter(m,i.VALIDATE_STATUS)+`

Material Name: `+t.name+`
Material Type: `+t.type+`

Program Info Log: `+o+`
`+e+`
`+n)}}else o===``?(s===``||c===``)&&(u=!1):L(`WebGLProgram: Program Info Log:`,o);u&&(t.diagnostics={runnable:l,programLog:o,vertexShader:{log:s,prefix:h},fragmentShader:{log:c,prefix:g}})}i.deleteShader(b),i.deleteShader(x),C=new bu(i,m),w=Fu(i,m)}let C;this.getUniforms=function(){return C===void 0&&S(this),C};let w;this.getAttributes=function(){return w===void 0&&S(this),w};let T=n.rendererExtensionParallelShaderCompile===!1;return this.isReady=function(){return T===!1&&(T=i.getProgramParameter(m,Su)),T},this.destroy=function(){r.releaseStatesOfProgram(this),i.deleteProgram(m),this.program=void 0},this.type=n.shaderType,this.name=n.shaderName,this.id=Cu++,this.cacheKey=t,this.usedTimes=1,this.program=m,this.vertexShader=b,this.fragmentShader=x,this}var $u=0,ed=class{constructor(){this.shaderCache=new Map,this.materialCache=new Map}update(e,t,n){let r=this._getShaderCacheForMaterial(e);return r.has(t)===!1&&(r.add(t),t.usedTimes++),r.has(n)===!1&&(r.add(n),n.usedTimes++),this}remove(e){let t=this.materialCache.get(e);for(let e of t)e.usedTimes--,e.usedTimes===0&&this.shaderCache.delete(e.code);return this.materialCache.delete(e),this}getVertexShaderStage(e){return this._getShaderStage(e.vertexShader)}getFragmentShaderStage(e){return this._getShaderStage(e.fragmentShader)}dispose(){this.shaderCache.clear(),this.materialCache.clear()}_getShaderCacheForMaterial(e){let t=this.materialCache,n=t.get(e);return n===void 0&&(n=new Set,t.set(e,n)),n}_getShaderStage(e){let t=this.shaderCache,n=t.get(e);return n===void 0&&(n=new td(e),t.set(e,n)),n}},td=class{constructor(e){this.id=$u++,this.code=e,this.usedTimes=0}};function nd(e){return e===1030||e===37490||e===36285}function rd(e,t,n,r,i,a){let o=new hn,s=new ed,c=new Set,l=[],u=new Map,d=r.logarithmicDepthBuffer,f={MeshDepthMaterial:`depth`,MeshDistanceMaterial:`distance`,MeshNormalMaterial:`normal`,MeshBasicMaterial:`basic`,MeshLambertMaterial:`lambert`,MeshPhongMaterial:`phong`,MeshToonMaterial:`toon`,MeshStandardMaterial:`physical`,MeshPhysicalMaterial:`physical`,MeshMatcapMaterial:`matcap`,LineBasicMaterial:`basic`,LineDashedMaterial:`dashed`,PointsMaterial:`points`,ShadowMaterial:`shadow`,SpriteMaterial:`sprite`};function p(e){return c.add(e),e===0?`uv`:`uv${e}`}function m(i,o,l,u,m,h){let g=u.fog,_=m.geometry,v=i.isMeshStandardMaterial||i.isMeshLambertMaterial||i.isMeshPhongMaterial?u.environment:null,y=i.isMeshStandardMaterial||i.isMeshLambertMaterial&&!i.envMap||i.isMeshPhongMaterial&&!i.envMap,b=t.get(i.envMap||v,y),x=f[i.type],S=r.precision;i.precision!==null&&(S=r.getMaxPrecision(i.precision),S!==i.precision&&L(`WebGLProgram.getParameters:`,i.precision,`not supported, using`,S,`instead.`));let C=_.morphAttributes.position||_.morphAttributes.normal||_.morphAttributes.color,w=C===void 0?0:C.length,T=0;_.morphAttributes.position!==void 0&&(T=1),_.morphAttributes.normal!==void 0&&(T=2),_.morphAttributes.color!==void 0&&(T=3);let E,D,O,k;if(x){let e=jc[x];E=e.vertexShader,D=e.fragmentShader}else{E=i.vertexShader,D=i.fragmentShader;let e=s.getVertexShaderStage(i),t=s.getFragmentShaderStage(i);s.update(i,e,t),O=e.id,k=t.id}let A=e.getRenderTarget(),ee=e.state.buffers.depth.getReversed(),te=m.isInstancedMesh===!0,ne=m.isBatchedMesh===!0,j=!!i.map,re=!!i.matcap,M=!!b,ie=M&&b.isPMREMTexture===!0,ae=!!i.aoMap,oe=!!i.lightMap,se=!!i.bumpMap&&i.wireframe===!1,ce=!!i.normalMap,le=!!i.displacementMap,ue=!!i.emissiveMap,N=!!i.metalnessMap,de=!!i.roughnessMap,fe=i.anisotropy>0,pe=i.clearcoat>0,me=i.diffuseRoughness>0,he=i.dispersion>0,ge=i.retroreflectivity>0,_e=i.iridescence>0,ve=i.sheen>0,ye=i.transmission>0,be=fe&&!!i.anisotropyMap,xe=pe&&!!i.clearcoatMap,Se=pe&&!!i.clearcoatNormalMap,Ce=pe&&!!i.clearcoatRoughnessMap,we=me&&!!i.diffuseRoughnessMap,Te=_e&&!!i.iridescenceMap,Ee=_e&&!!i.iridescenceThicknessMap,De=ve&&!!i.sheenColorMap,Oe=ve&&!!i.sheenRoughnessMap,ke=!!i.specularMap,Ae=!!i.specularColorMap,je=!!i.specularIntensityMap,Me=ye&&!!i.transmissionMap,Ne=ye&&!!i.thicknessMap,Pe=!!i.gradientMap,Fe=!!i.alphaMap,P=i.alphaTest>0,Ie=!!i.alphaHash,Le=!!i.extensions,Re=0;i.toneMapped&&(A===null||A.isXRRenderTarget===!0)&&(Re=e.toneMapping);let F=ie?b.isCompressedCubeTexture?b.image[0].mipmaps:b.mipmaps:null,ze={shaderID:x,shaderType:i.type,shaderName:i.name,vertexShader:E,fragmentShader:D,defines:i.defines,customVertexShaderID:O,customFragmentShaderID:k,isRawShaderMaterial:i.isRawShaderMaterial===!0,glslVersion:i.glslVersion,precision:S,batching:ne,batchingColor:ne&&m._colorsTexture!==null,instancing:te,instancingColor:te&&m.instanceColor!==null,instancingMorph:te&&m.morphTexture!==null,outputColorSpace:A===null?e.outputColorSpace:A.isXRRenderTarget===!0?A.texture.colorSpace:Ht.workingColorSpace,alphaToCoverage:!!i.alphaToCoverage,map:j,matcap:re,envMap:M,envMapMode:M&&b.mapping,envMapPMREM:ie,envMapMaxLod:ie?F.length-1:null,envMapSize:ie?F[0].width:null,aoMap:ae,lightMap:oe,bumpMap:se,normalMap:ce,displacementMap:le,emissiveMap:ue,normalMapObjectSpace:ce&&i.normalMapType===1,normalMapTangentSpace:ce&&i.normalMapType===0,packedNormalMap:ce&&i.normalMapType===0&&nd(i.normalMap.format),metalnessMap:N,roughnessMap:de,anisotropy:fe,anisotropyMap:be,clearcoat:pe,clearcoatMap:xe,clearcoatNormalMap:Se,clearcoatRoughnessMap:Ce,diffuseRoughness:me,diffuseRoughnessMap:we,dispersion:he,retroreflection:ge,iridescence:_e,iridescenceMap:Te,iridescenceThicknessMap:Ee,sheen:ve,sheenColorMap:De,sheenRoughnessMap:Oe,specularMap:ke,specularColorMap:Ae,specularIntensityMap:je,transmission:ye,transmissionMap:Me,thicknessMap:Ne,gradientMap:Pe,opaque:i.transparent===!1&&i.blending===1&&i.alphaToCoverage===!1,alphaMap:Fe,alphaTest:P,alphaHash:Ie,combine:i.combine,mapUv:j&&p(i.map.channel),aoMapUv:ae&&p(i.aoMap.channel),lightMapUv:oe&&p(i.lightMap.channel),bumpMapUv:se&&p(i.bumpMap.channel),normalMapUv:ce&&p(i.normalMap.channel),displacementMapUv:le&&p(i.displacementMap.channel),emissiveMapUv:ue&&p(i.emissiveMap.channel),metalnessMapUv:N&&p(i.metalnessMap.channel),roughnessMapUv:de&&p(i.roughnessMap.channel),anisotropyMapUv:be&&p(i.anisotropyMap.channel),clearcoatMapUv:xe&&p(i.clearcoatMap.channel),clearcoatNormalMapUv:Se&&p(i.clearcoatNormalMap.channel),clearcoatRoughnessMapUv:Ce&&p(i.clearcoatRoughnessMap.channel),diffuseRoughnessMapUv:we&&p(i.diffuseRoughnessMap.channel),iridescenceMapUv:Te&&p(i.iridescenceMap.channel),iridescenceThicknessMapUv:Ee&&p(i.iridescenceThicknessMap.channel),sheenColorMapUv:De&&p(i.sheenColorMap.channel),sheenRoughnessMapUv:Oe&&p(i.sheenRoughnessMap.channel),specularMapUv:ke&&p(i.specularMap.channel),specularColorMapUv:Ae&&p(i.specularColorMap.channel),specularIntensityMapUv:je&&p(i.specularIntensityMap.channel),transmissionMapUv:Me&&p(i.transmissionMap.channel),thicknessMapUv:Ne&&p(i.thicknessMap.channel),alphaMapUv:Fe&&p(i.alphaMap.channel),vertexTangents:!!_.attributes.tangent&&(ce||fe),vertexNormals:!!_.attributes.normal,vertexColors:i.vertexColors,vertexAlphas:i.vertexColors===!0&&!!_.attributes.color&&_.attributes.color.itemSize===4,pointsUvs:m.isPoints===!0&&!!_.attributes.uv&&(j||Fe),fog:!!g,useFog:i.fog===!0,fogExp2:!!g&&g.isFogExp2,flatShading:i.wireframe===!1&&(i.flatShading===!0||_.attributes.normal===void 0&&ce===!1&&(i.isMeshLambertMaterial||i.isMeshPhongMaterial||i.isMeshStandardMaterial||i.isMeshPhysicalMaterial)),sizeAttenuation:i.sizeAttenuation===!0,logarithmicDepthBuffer:d,reversedDepthBuffer:ee,skinning:m.isSkinnedMesh===!0,hasPositionAttribute:_.attributes.position!==void 0,morphTargets:_.morphAttributes.position!==void 0,morphNormals:_.morphAttributes.normal!==void 0,morphColors:_.morphAttributes.color!==void 0,morphTargetsCount:w,morphTextureStride:T,numSunLights:o.sun.length,numDirLights:o.directional.length,numPointLights:o.point.length,numSpotLights:o.spot.length,numSpotLightMaps:o.spotLightMap.length,numRectAreaLights:o.rectArea.length,numHemiLights:o.hemi.length,numSunLightShadows:o.sunShadowMap.length,numDirLightShadows:o.directionalShadowMap.length,numPointLightShadows:o.pointShadowMap.length,numSpotLightShadows:o.spotShadowMap.length,numSpotLightShadowsWithMaps:o.numSpotLightShadowsWithMaps,numLightProbes:o.numLightProbes,numLightProbeGrids:h.filter(e=>e.texture!==null).length,numClippingPlanes:a.numPlanes,numClipIntersection:a.numIntersection,dithering:i.dithering,shadowMapEnabled:e.shadowMap.enabled&&l.length>0,shadowMapType:e.shadowMap.type,toneMapping:Re,decodeVideoTexture:j&&i.map.isVideoTexture===!0&&Ht.getTransfer(i.map.colorSpace)===`srgb`,decodeVideoTextureEmissive:ue&&i.emissiveMap.isVideoTexture===!0&&Ht.getTransfer(i.emissiveMap.colorSpace)===`srgb`,premultipliedAlpha:i.premultipliedAlpha,doubleSided:i.side===2,flipSided:i.side===1,useDepthPacking:i.depthPacking>=0,depthPacking:i.depthPacking||0,index0AttributeName:i.index0AttributeName,extensionClipCullDistance:Le&&i.extensions.clipCullDistance===!0&&n.has(`WEBGL_clip_cull_distance`),extensionMultiDraw:(Le&&i.extensions.multiDraw===!0||ne)&&n.has(`WEBGL_multi_draw`),rendererExtensionParallelShaderCompile:n.has(`KHR_parallel_shader_compile`),customProgramCacheKey:i.customProgramCacheKey()};return ze.vertexUv1s=c.has(1),ze.vertexUv2s=c.has(2),ze.vertexUv3s=c.has(3),c.clear(),ze}function h(t){let n=[];if(t.shaderID?n.push(t.shaderID):(n.push(t.customVertexShaderID),n.push(t.customFragmentShaderID)),t.defines!==void 0)for(let e in t.defines)n.push(e),n.push(t.defines[e]);return t.isRawShaderMaterial===!1&&(g(n,t),_(n,t),n.push(e.outputColorSpace)),n.push(t.customProgramCacheKey),n.join()}function g(e,t){e.push(t.precision),e.push(t.outputColorSpace),e.push(t.envMapMode),e.push(t.envMapPMREM),e.push(t.envMapMaxLod),e.push(t.envMapSize),e.push(t.mapUv),e.push(t.alphaMapUv),e.push(t.lightMapUv),e.push(t.aoMapUv),e.push(t.bumpMapUv),e.push(t.normalMapUv),e.push(t.displacementMapUv),e.push(t.emissiveMapUv),e.push(t.metalnessMapUv),e.push(t.roughnessMapUv),e.push(t.anisotropyMapUv),e.push(t.clearcoatMapUv),e.push(t.clearcoatNormalMapUv),e.push(t.clearcoatRoughnessMapUv),e.push(t.diffuseRoughnessMapUv),e.push(t.iridescenceMapUv),e.push(t.iridescenceThicknessMapUv),e.push(t.sheenColorMapUv),e.push(t.sheenRoughnessMapUv),e.push(t.specularMapUv),e.push(t.specularColorMapUv),e.push(t.specularIntensityMapUv),e.push(t.transmissionMapUv),e.push(t.thicknessMapUv),e.push(t.combine),e.push(t.fogExp2),e.push(t.sizeAttenuation),e.push(t.morphTargetsCount),e.push(t.numSunLights),e.push(t.numDirLights),e.push(t.numPointLights),e.push(t.numSpotLights),e.push(t.numSpotLightMaps),e.push(t.numHemiLights),e.push(t.numRectAreaLights),e.push(t.numSunLightShadows),e.push(t.numDirLightShadows),e.push(t.numPointLightShadows),e.push(t.numSpotLightShadows),e.push(t.numSpotLightShadowsWithMaps),e.push(t.numLightProbes),e.push(t.numLightProbeGrids),e.push(t.shadowMapType),e.push(t.toneMapping),e.push(t.numClippingPlanes),e.push(t.numClipIntersection),e.push(t.depthPacking)}function _(e,t){o.disableAll(),t.instancing&&o.enable(0),t.instancingColor&&o.enable(1),t.instancingMorph&&o.enable(2),t.matcap&&o.enable(3),t.envMap&&o.enable(4),t.normalMapObjectSpace&&o.enable(5),t.normalMapTangentSpace&&o.enable(6),t.clearcoat&&o.enable(7),t.iridescence&&o.enable(8),t.alphaTest&&o.enable(9),t.vertexColors&&o.enable(10),t.vertexAlphas&&o.enable(11),t.vertexUv1s&&o.enable(12),t.vertexUv2s&&o.enable(13),t.vertexUv3s&&o.enable(14),t.vertexTangents&&o.enable(15),t.anisotropy&&o.enable(16),t.alphaHash&&o.enable(17),t.batching&&o.enable(18),t.dispersion&&o.enable(19),t.retroreflection&&o.enable(24),t.diffuseRoughness&&o.enable(25),t.batchingColor&&o.enable(20),t.gradientMap&&o.enable(21),t.packedNormalMap&&o.enable(22),t.vertexNormals&&o.enable(23),e.push(o.mask),o.disableAll(),t.fog&&o.enable(0),t.useFog&&o.enable(1),t.flatShading&&o.enable(2),t.logarithmicDepthBuffer&&o.enable(3),t.reversedDepthBuffer&&o.enable(4),t.skinning&&o.enable(5),t.morphTargets&&o.enable(6),t.morphNormals&&o.enable(7),t.morphColors&&o.enable(8),t.premultipliedAlpha&&o.enable(9),t.shadowMapEnabled&&o.enable(10),t.doubleSided&&o.enable(11),t.flipSided&&o.enable(12),t.useDepthPacking&&o.enable(13),t.dithering&&o.enable(14),t.transmission&&o.enable(15),t.sheen&&o.enable(16),t.opaque&&o.enable(17),t.pointsUvs&&o.enable(18),t.decodeVideoTexture&&o.enable(19),t.decodeVideoTextureEmissive&&o.enable(20),t.alphaToCoverage&&o.enable(21),t.numLightProbeGrids>0&&o.enable(22),t.hasPositionAttribute&&o.enable(23),e.push(o.mask)}function v(e){let t=f[e.type],n;if(t){let e=jc[t];n=qo.clone(e.uniforms)}else n=e.uniforms;return n}function y(t,n){let r=u.get(n);return r===void 0?(r=new Qu(e,n,t,i),l.push(r),u.set(n,r)):++r.usedTimes,r}function b(e){if(--e.usedTimes===0){let t=l.indexOf(e);l[t]=l[l.length-1],l.pop(),u.delete(e.cacheKey),e.destroy()}}function x(e){s.remove(e)}function S(){s.dispose()}return{getParameters:m,getProgramCacheKey:h,getUniforms:v,acquireProgram:y,releaseProgram:b,releaseShaderCache:x,programs:l,dispose:S}}function id(){let e=new WeakMap;function t(t){return e.has(t)}function n(t){let n=e.get(t);return n===void 0&&(n={},e.set(t,n)),n}function r(t){e.delete(t)}function i(t,n,r){e.get(t)[n]=r}function a(){e=new WeakMap}return{has:t,get:n,remove:r,update:i,dispose:a}}function ad(e,t){return e.groupOrder===t.groupOrder?e.renderOrder===t.renderOrder?e.material.id===t.material.id?e.materialVariant===t.materialVariant?e.z===t.z?e.id-t.id:e.z-t.z:e.materialVariant-t.materialVariant:e.material.id-t.material.id:e.renderOrder-t.renderOrder:e.groupOrder-t.groupOrder}function od(e,t){return e.groupOrder===t.groupOrder?e.renderOrder===t.renderOrder?e.z===t.z?e.id-t.id:t.z-e.z:e.renderOrder-t.renderOrder:e.groupOrder-t.groupOrder}function sd(){let e=[],t=0,n=[],r=[],i=[];function a(){t=0,n.length=0,r.length=0,i.length=0}function o(e){let t=0;return e.isInstancedMesh&&(t+=2),e.isSkinnedMesh&&(t+=1),t}function s(n,r,i,a,s,c){let l=e[t];return l===void 0?(l={id:n.id,object:n,geometry:r,material:i,materialVariant:o(n),groupOrder:a,renderOrder:n.renderOrder,z:s,group:c},e[t]=l):(l.id=n.id,l.object=n,l.geometry=r,l.material=i,l.materialVariant=o(n),l.groupOrder=a,l.renderOrder=n.renderOrder,l.z=s,l.group=c),t++,l}function c(e,t,a,o,c,l,u){u.reversedDepth===!0&&(c=-c);let d=s(e,t,a,o,c,l);a.transmission>0?r.push(d):a.transparent===!0?i.push(d):n.push(d)}function l(e,t,a,o,c,l){let u=s(e,t,a,o,c,l);a.transmission>0?r.unshift(u):a.transparent===!0?i.unshift(u):n.unshift(u)}function u(e,t){n.length>1&&n.sort(e||ad),r.length>1&&r.sort(t||od),i.length>1&&i.sort(t||od)}function d(){for(let n=t,r=e.length;n<r;n++){let t=e[n];if(t.id===null)break;t.id=null,t.object=null,t.geometry=null,t.material=null,t.group=null}}return{opaque:n,transmissive:r,transparent:i,init:a,push:c,unshift:l,finish:d,sort:u}}function cd(){let e=new WeakMap;function t(t,n){let r=e.get(t),i;return r===void 0?(i=new sd,e.set(t,[i])):n>=r.length?(i=new sd,r.push(i)):i=r[n],i}function n(){e=new WeakMap}return{get:t,dispose:n}}function ld(){let e={};return{get:function(t){if(e[t.id]!==void 0)return e[t.id];let n;switch(t.type){case`SunLight`:case`DirectionalLight`:n={direction:new V,color:new W};break;case`SpotLight`:n={position:new V,direction:new V,color:new W,distance:0,coneCos:0,penumbraCos:0,decay:0};break;case`PointLight`:n={position:new V,color:new W,distance:0,decay:0};break;case`HemisphereLight`:n={direction:new V,skyColor:new W,groundColor:new W};break;case`RectAreaLight`:n={color:new W,position:new V,halfWidth:new V,halfHeight:new V}}return e[t.id]=n,n}}}function ud(){let e={};return{get:function(t){if(e[t.id]!==void 0)return e[t.id];let n;switch(t.type){case`SunLight`:case`DirectionalLight`:n={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new B};break;case`SpotLight`:n={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new B};break;case`PointLight`:n={shadowIntensity:1,shadowBias:0,shadowNormalBias:0,shadowRadius:1,shadowMapSize:new B,shadowCameraNear:1,shadowCameraFar:1e3}}return e[t.id]=n,n}}}var dd=0;function fd(e,t){return(t.castShadow?2:0)-(e.castShadow?2:0)+ +!!t.map-!!e.map}function pd(e){let t=new ld,n=ud(),r={version:0,hash:{sunLength:-1,directionalLength:-1,pointLength:-1,spotLength:-1,rectAreaLength:-1,hemiLength:-1,numSunShadows:-1,numDirectionalShadows:-1,numPointShadows:-1,numSpotShadows:-1,numSpotMaps:-1,numLightProbes:-1},ambient:[0,0,0],probe:[],sun:[],sunShadow:[],sunShadowMap:[],sunShadowMatrix:[],sunShadowCascade:[],directional:[],directionalShadow:[],directionalShadowMap:[],directionalShadowMatrix:[],spot:[],spotLightMap:[],spotShadow:[],spotShadowMap:[],spotLightMatrix:[],rectArea:[],rectAreaLTC1:null,rectAreaLTC2:null,point:[],pointShadow:[],pointShadowMap:[],pointShadowMatrix:[],hemi:[],numSpotLightShadowsWithMaps:0,numLightProbes:0};for(let e=0;e<9;e++)r.probe.push(new V);let i=new V,a=new H,o=new H;function s(i){let a=0,o=0,s=0;for(let e=0;e<9;e++)r.probe[e].set(0,0,0);let c=0,l=0,u=0,d=0,f=0,p=0,m=0,h=0,g=0,_=0,v=0,y=0,b=0,x=0;i.sort(fd);for(let e=0,S=i.length;e<S;e++){let S=i[e],C=S.color,w=S.intensity,T=S.distance,E=null;if(S.shadow&&S.shadow.map&&(E=S.shadow.map.texture.format===1030?S.shadow.map.texture:S.shadow.map.depthTexture||S.shadow.map.texture),S.isAmbientLight)a+=C.r*w,o+=C.g*w,s+=C.b*w;else if(S.isLightProbe){for(let e=0;e<9;e++)r.probe[e].addScaledVector(S.sh.coefficients[e],w);x++}else if(S.isSunLight){let e=t.get(S);if(e.color.copy(S.color).multiplyScalar(S.intensity),S.castShadow){let e=S.shadow,t=n.get(S);t.shadowIntensity=e.intensity,t.shadowBias=e.bias,t.shadowNormalBias=e.normalBias,t.shadowRadius=e.radius,t.shadowMapSize.copy(e.mapSize).multiply(e.getFrameExtents()),r.sunShadow[l]=t,r.sunShadowMap[l]=E;let i=e.getViewportCount();for(let t=0;t<i;t++)r.sunShadowMatrix[u+t]=e.getMatrix(t),r.sunShadowCascade[u+t]=e._cascadeData[t];u+=i,l++}r.sun[c]=e,c++}else if(S.isDirectionalLight){let e=t.get(S);if(e.color.copy(S.color).multiplyScalar(S.intensity),S.castShadow){let e=S.shadow,t=n.get(S);t.shadowIntensity=e.intensity,t.shadowBias=e.bias,t.shadowNormalBias=e.normalBias,t.shadowRadius=e.radius,t.shadowMapSize=e.mapSize,r.directionalShadow[d]=t,r.directionalShadowMap[d]=E,r.directionalShadowMatrix[d]=S.shadow.matrix,g++}r.directional[d]=e,d++}else if(S.isSpotLight){let e=t.get(S);e.position.setFromMatrixPosition(S.matrixWorld),e.color.copy(C).multiplyScalar(w),e.distance=T,e.coneCos=Math.cos(S.angle),e.penumbraCos=Math.cos(S.angle*(1-S.penumbra)),e.decay=S.decay,r.spot[p]=e;let i=S.shadow;if(S.map&&(r.spotLightMap[y]=S.map,y++,i.updateMatrices(S),S.castShadow&&b++),r.spotLightMatrix[p]=i.matrix,S.castShadow){let e=n.get(S);e.shadowIntensity=i.intensity,e.shadowBias=i.bias,e.shadowNormalBias=i.normalBias,e.shadowRadius=i.radius,e.shadowMapSize=i.mapSize,r.spotShadow[p]=e,r.spotShadowMap[p]=E,v++}p++}else if(S.isRectAreaLight){let e=t.get(S);e.color.copy(C).multiplyScalar(w),e.halfWidth.set(S.width*.5,0,0),e.halfHeight.set(0,S.height*.5,0),r.rectArea[m]=e,m++}else if(S.isPointLight){let e=t.get(S);if(e.color.copy(S.color).multiplyScalar(S.intensity),e.distance=S.distance,e.decay=S.decay,S.castShadow){let e=S.shadow,t=n.get(S);t.shadowIntensity=e.intensity,t.shadowBias=e.bias,t.shadowNormalBias=e.normalBias,t.shadowRadius=e.radius,t.shadowMapSize=e.mapSize,t.shadowCameraNear=e.camera.near,t.shadowCameraFar=e.camera.far,r.pointShadow[f]=t,r.pointShadowMap[f]=E,r.pointShadowMatrix[f]=S.shadow.matrix,_++}r.point[f]=e,f++}else if(S.isHemisphereLight){let e=t.get(S);e.skyColor.copy(S.color).multiplyScalar(w),e.groundColor.copy(S.groundColor).multiplyScalar(w),r.hemi[h]=e,h++}}m>0&&(e.has(`OES_texture_float_linear`)===!0?(r.rectAreaLTC1=Z.LTC_FLOAT_1,r.rectAreaLTC2=Z.LTC_FLOAT_2):(r.rectAreaLTC1=Z.LTC_HALF_1,r.rectAreaLTC2=Z.LTC_HALF_2)),r.ambient[0]=a,r.ambient[1]=o,r.ambient[2]=s;let S=r.hash;(S.sunLength!==c||S.directionalLength!==d||S.pointLength!==f||S.spotLength!==p||S.rectAreaLength!==m||S.hemiLength!==h||S.numSunShadows!==l||S.numDirectionalShadows!==g||S.numPointShadows!==_||S.numSpotShadows!==v||S.numSpotMaps!==y||S.numLightProbes!==x)&&(r.sun.length=c,r.directional.length=d,r.spot.length=p,r.rectArea.length=m,r.point.length=f,r.hemi.length=h,r.sunShadow.length=l,r.sunShadowMap.length=l,r.sunShadowMatrix.length=u,r.sunShadowCascade.length=u,r.directionalShadow.length=g,r.directionalShadowMap.length=g,r.directionalShadowMatrix.length=g,r.pointShadow.length=_,r.pointShadowMap.length=_,r.pointShadowMatrix.length=_,r.spotShadow.length=v,r.spotShadowMap.length=v,r.spotLightMatrix.length=v+y-b,r.spotLightMap.length=y,r.numSpotLightShadowsWithMaps=b,r.numLightProbes=x,S.sunLength=c,S.directionalLength=d,S.pointLength=f,S.spotLength=p,S.rectAreaLength=m,S.hemiLength=h,S.numSunShadows=l,S.numDirectionalShadows=g,S.numPointShadows=_,S.numSpotShadows=v,S.numSpotMaps=y,S.numLightProbes=x,r.version=dd++)}function c(e,t){let n=0,s=0,c=0,l=0,u=0,d=0,f=t.matrixWorldInverse;for(let t=0,p=e.length;t<p;t++){let p=e[t];if(p.isSunLight){let e=r.sun[n];e.direction.setFromMatrixPosition(p.matrixWorld),e.direction.transformDirection(f),n++}else if(p.isDirectionalLight){let e=r.directional[s];e.direction.setFromMatrixPosition(p.matrixWorld),i.setFromMatrixPosition(p.target.matrixWorld),e.direction.sub(i),e.direction.transformDirection(f),s++}else if(p.isSpotLight){let e=r.spot[l];e.position.setFromMatrixPosition(p.matrixWorld),e.position.applyMatrix4(f),e.direction.setFromMatrixPosition(p.matrixWorld),i.setFromMatrixPosition(p.target.matrixWorld),e.direction.sub(i),e.direction.transformDirection(f),l++}else if(p.isRectAreaLight){let e=r.rectArea[u];e.position.setFromMatrixPosition(p.matrixWorld),e.position.applyMatrix4(f),o.identity(),a.copy(p.matrixWorld),a.premultiply(f),o.extractRotation(a),e.halfWidth.set(p.width*.5,0,0),e.halfHeight.set(0,p.height*.5,0),e.halfWidth.applyMatrix4(o),e.halfHeight.applyMatrix4(o),u++}else if(p.isPointLight){let e=r.point[c];e.position.setFromMatrixPosition(p.matrixWorld),e.position.applyMatrix4(f),c++}else if(p.isHemisphereLight){let e=r.hemi[d];e.direction.setFromMatrixPosition(p.matrixWorld),e.direction.transformDirection(f),d++}}}return{setup:s,setupView:c,state:r}}function md(e){let t=new pd(e),n=[],r=[],i=[];function a(e){u.camera=e,n.length=0,r.length=0,i.length=0}function o(e){e.isLightProbeGrid?i.push(e):n.push(e)}function s(e){r.push(e)}function c(){t.setup(n),i.sort((e,t)=>e.priority-t.priority||e.id-t.id)}function l(e){t.setupView(n,e)}let u={lightsArray:n,shadowsArray:r,lightProbeGridArray:i,camera:null,lights:t,transmissionRenderTarget:{},textureUnits:0};return{init:a,state:u,setupLights:c,setupLightsView:l,pushLight:o,pushShadow:s}}function hd(e){let t=new WeakMap;function n(n,r=0){let i=t.get(n),a;return i===void 0?(a=new md(e),t.set(n,[a])):r>=i.length?(a=new md(e),i.push(a)):a=i[r],a}function r(){t=new WeakMap}return{get:n,dispose:r}}var gd=`void main() {
	gl_Position = vec4( position, 1.0 );
}`,_d=`uniform sampler2D shadow_pass;
uniform vec2 resolution;
uniform float radius;
void main() {
	const float samples = float( VSM_SAMPLES );
	float mean = 0.0;
	float squared_mean = 0.0;
	float uvStride = samples <= 1.0 ? 0.0 : 2.0 / ( samples - 1.0 );
	float uvStart = samples <= 1.0 ? 0.0 : - 1.0;
	for ( float i = 0.0; i < samples; i ++ ) {
		float uvOffset = uvStart + i * uvStride;
		#ifdef HORIZONTAL_PASS
			vec2 distribution = texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( uvOffset, 0.0 ) * radius ) / resolution ).rg;
			mean += distribution.x;
			squared_mean += distribution.y * distribution.y + distribution.x * distribution.x;
		#else
			float depth = texture2D( shadow_pass, ( gl_FragCoord.xy + vec2( 0.0, uvOffset ) * radius ) / resolution ).r;
			mean += depth;
			squared_mean += depth * depth;
		#endif
	}
	mean = mean / samples;
	squared_mean = squared_mean / samples;
	float std_dev = sqrt( max( 0.0, squared_mean - mean * mean ) );
	gl_FragColor = vec4( mean, std_dev, 0.0, 1.0 );
}`,vd=[new V(1,0,0),new V(-1,0,0),new V(0,1,0),new V(0,-1,0),new V(0,0,1),new V(0,0,-1)],yd=[new V(0,-1,0),new V(0,-1,0),new V(0,0,1),new V(0,0,-1),new V(0,-1,0),new V(0,-1,0)],bd=new H,xd=new V,Sd=new V;function Cd(e,t,n){let r=new Bi,a=new B,o=new B,c=new $t,l=new es,u=new ts,d={},f=n.maxTextureSize,p={0:1,1:0,2:2},m=new Xo({defines:{VSM_SAMPLES:8},uniforms:{shadow_pass:{value:null},resolution:{value:new B},radius:{value:4}},vertexShader:gd,fragmentShader:_d}),v=m.clone();v.defines.HORIZONTAL_PASS=1;let y=new Lr;y.setAttribute(`position`,new G(new Float32Array([-1,-1,.5,3,-1,.5,-1,3,.5]),3));let b=new q(y,m),x=this;this.enabled=!1,this.autoUpdate=!0,this.needsUpdate=!1,this.type=1;let S=this.type;this.render=function(t,n,l){if(x.enabled===!1||x.autoUpdate===!1&&x.needsUpdate===!1||t.length===0)return;this.type===2&&(L(`WebGLShadowMap: PCFSoftShadowMap has been removed. Using PCFShadowMap instead.`),this.type=1);let u=e.getRenderTarget(),d=e.getActiveCubeFace(),p=e.getActiveMipmapLevel(),m=e.state;m.setBlending(0),m.buffers.depth.getReversed()===!0?m.buffers.color.setClear(0,0,0,0):m.buffers.color.setClear(1,1,1,1),m.buffers.depth.setTest(!0),m.setScissorTest(!1);let v=S!==this.type;v&&n.traverse(function(e){e.material&&(Array.isArray(e.material)?e.material.forEach(e=>e.needsUpdate=!0):e.material.needsUpdate=!0)});for(let u=0,d=t.length;u<d;u++){let d=t[u],p=d.shadow;if(p===void 0){L(`WebGLShadowMap:`,d,`has no shadow.`);continue}if(p.autoUpdate===!1&&p.needsUpdate===!1)continue;a.copy(p.mapSize);let y=p.getFrameExtents();a.multiply(y),o.copy(p.mapSize),(a.x>f||a.y>f)&&(a.x>f&&(o.x=Math.floor(f/y.x),a.x=o.x*y.x,p.mapSize.x=o.x),a.y>f&&(o.y=Math.floor(f/y.y),a.y=o.y*y.y,p.mapSize.y=o.y));let b=e.state.buffers.depth.getReversed();if(p.camera._reversedDepth=b,p.map===null||v===!0){if(p.map!==null&&(p.map.depthTexture!==null&&(p.map.depthTexture.dispose(),p.map.depthTexture=null),p.map.dispose()),this.type===3){if(d.isPointLight){L(`WebGLShadowMap: VSM shadow maps are not supported for PointLights. Use PCF or BasicShadowMap instead.`);continue}p.map=new tn(a.x,a.y,{format:A,type:_,minFilter:s,magFilter:s,generateMipmaps:!1}),p.map.texture.name=d.name+`.shadowMap`,p.map.depthTexture=new fa(a.x,a.y,g),p.map.depthTexture.name=d.name+`.shadowMapDepth`,p.map.depthTexture.format=E,p.map.depthTexture.compareFunction=null,p.map.depthTexture.minFilter=i,p.map.depthTexture.magFilter=i}else d.isPointLight?(p.map=new Bc(a.x),p.map.depthTexture=new pa(a.x,h)):(p.map=new tn(a.x,a.y),p.map.depthTexture=new fa(a.x,a.y,h)),p.map.depthTexture.name=d.name+`.shadowMap`,p.map.depthTexture.format=E,this.type===1?(p.map.depthTexture.compareFunction=b?518:515,p.map.depthTexture.minFilter=s,p.map.depthTexture.magFilter=s):(p.map.depthTexture.compareFunction=null,p.map.depthTexture.minFilter=i,p.map.depthTexture.magFilter=i);p.camera.updateProjectionMatrix()}p.map.isWebGLCubeRenderTarget!==!0&&(p.map.width!==a.x||p.map.height!==a.y)&&p.map.setSize(a.x,a.y);let x=p.map.isWebGLCubeRenderTarget?6:p.getViewportCount();d.isPointLight!==!0&&p.updateMatrices(d,l);let S=p.camera.layers.mask&4294967294?p.camera.layers:l.layers;for(let t=0;t<x;t++){let i=p.getCamera(t);if(d.isPointLight){let e=p.camera,n=p.matrix,r=d.distance||e.far;r!==e.far&&(e.far=r,e.updateProjectionMatrix()),xd.setFromMatrixPosition(d.matrixWorld),e.position.copy(xd),Sd.copy(e.position),Sd.add(vd[t]),e.up.copy(yd[t]),e.lookAt(Sd),e.updateMatrixWorld(),n.makeTranslation(-xd.x,-xd.y,-xd.z),bd.multiplyMatrices(e.projectionMatrix,e.matrixWorldInverse),p._frustum.setFromProjectionMatrix(bd,e.coordinateSystem,e.reversedDepth)}if(p.map.isWebGLCubeRenderTarget)e.setRenderTarget(p.map,t),e.clear();else{t===0&&(e.setRenderTarget(p.map),e.clear());let n=p.getViewport(t);c.set(o.x*n.x,o.y*n.y,o.x*n.z,o.y*n.w),m.viewport(c)}r=p.getFrustum(t),T(n,l,i,d,S,this.type)}p.isPointLightShadow!==!0&&this.type===3&&C(p,l),p.needsUpdate=!1}S=this.type,x.needsUpdate=!1,e.setRenderTarget(u,d,p)};function C(n,r){let i=t.update(b);m.defines.VSM_SAMPLES!==n.blurSamples&&(m.defines.VSM_SAMPLES=n.blurSamples,v.defines.VSM_SAMPLES=n.blurSamples,m.needsUpdate=!0,v.needsUpdate=!0),n.mapPass===null?n.mapPass=new tn(a.x,a.y,{format:A,type:_}):(n.mapPass.width!==n.map.width||n.mapPass.height!==n.map.height)&&n.mapPass.setSize(n.map.width,n.map.height),m.uniforms.shadow_pass.value=n.map.depthTexture,m.uniforms.resolution.value.set(n.map.width,n.map.height),m.uniforms.radius.value=n.radius,e.setRenderTarget(n.mapPass),e.clear(),e.renderBufferDirect(r,null,i,m,b,null),v.uniforms.shadow_pass.value=n.mapPass.texture,v.uniforms.resolution.value.set(n.map.width,n.map.height),v.uniforms.radius.value=n.radius,e.setRenderTarget(n.map),e.clear(),e.renderBufferDirect(r,null,i,v,b,null)}function w(t,n,r,i){let a=null,o=r.isPointLight===!0?t.customDistanceMaterial:t.customDepthMaterial;if(o!==void 0)a=o;else if(a=r.isPointLight===!0?u:l,e.localClippingEnabled&&n.clipShadows===!0&&Array.isArray(n.clippingPlanes)&&n.clippingPlanes.length!==0||n.displacementMap&&n.displacementScale!==0||n.alphaMap&&n.alphaTest>0||n.map&&n.alphaTest>0||n.alphaToCoverage===!0){let e=a.uuid,t=n.uuid,r=d[e];r===void 0&&(r={},d[e]=r);let i=r[t];i===void 0&&(i=a.clone(),r[t]=i,n.addEventListener(`dispose`,D)),a=i}if(a.visible=n.visible,a.wireframe=n.wireframe,i===3?a.side=n.shadowSide===null?n.side:n.shadowSide:a.side=n.shadowSide===null?p[n.side]:n.shadowSide,a.alphaMap=n.alphaMap,a.alphaTest=n.alphaToCoverage===!0?.5:n.alphaTest,a.map=n.map,a.clipShadows=n.clipShadows,a.clippingPlanes=n.clippingPlanes,a.clipIntersection=n.clipIntersection,a.displacementMap=n.displacementMap,a.displacementScale=n.displacementScale,a.displacementBias=n.displacementBias,a.wireframeLinewidth=n.wireframeLinewidth,a.linewidth=n.linewidth,r.isPointLight===!0&&a.isMeshDistanceMaterial===!0){let t=e.properties.get(a);t.light=r}return a}function T(n,i,a,o,s,c){if(n.visible===!1)return;if(n.layers.test(s)&&(n.isMesh||n.isLine||n.isPoints)&&(n.castShadow||n.receiveShadow&&c===3)&&(!n.frustumCulled||n.intersectsFrustum(r))){n.modelViewMatrix.multiplyMatrices(a.matrixWorldInverse,n.matrixWorld);let r=t.update(n),s=n.material;if(Array.isArray(s)){let t=r.groups;for(let l=0,u=t.length;l<u;l++){let u=t[l],d=s[u.materialIndex];if(d&&d.visible){let t=w(n,d,o,c);n.onBeforeShadow(e,n,i,a,r,t,u),e.renderBufferDirect(a,null,r,t,n,u),n.onAfterShadow(e,n,i,a,r,t,u)}}}else if(s.visible){let t=w(n,s,o,c);n.onBeforeShadow(e,n,i,a,r,t,null),e.renderBufferDirect(a,null,r,t,n,null),n.onAfterShadow(e,n,i,a,r,t,null)}}let l=n.children;for(let e=0,t=l.length;e<t;e++)T(l[e],i,a,o,s,c)}function D(e){e.target.removeEventListener(`dispose`,D);for(let t in d){let n=d[t],r=e.target.uuid;r in n&&(n[r].dispose(),delete n[r])}}}function wd(e,t){function n(){let t=!1,n=new $t,r=null,i=new $t(0,0,0,0);return{setMask:function(n){r!==n&&!t&&(e.colorMask(n,n,n,n),r=n)},setLocked:function(e){t=e},setClear:function(t,r,a,o,s){s===!0&&(t*=o,r*=o,a*=o),n.set(t,r,a,o),i.equals(n)===!1&&(e.clearColor(t,r,a,o),i.copy(n))},reset:function(){t=!1,r=null,i.set(-1,0,0,0)}}}function r(){let n=!1,r=!1,i=null,a=null,o=null;return{setReversed:function(e){if(r!==e){let n=t.get(`EXT_clip_control`);e?n.clipControlEXT(n.LOWER_LEFT_EXT,n.ZERO_TO_ONE_EXT):n.clipControlEXT(n.LOWER_LEFT_EXT,n.NEGATIVE_ONE_TO_ONE_EXT),r=e;let i=o;o=null,this.setClear(i)}},getReversed:function(){return r},setTest:function(t){t?N(e.DEPTH_TEST):de(e.DEPTH_TEST)},setMask:function(t){i!==t&&!n&&(e.depthMask(t),i=t)},setFunc:function(t){if(r&&(t=at[t]),a!==t){switch(t){case 0:e.depthFunc(e.NEVER);break;case 1:e.depthFunc(e.ALWAYS);break;case 2:e.depthFunc(e.LESS);break;case 3:e.depthFunc(e.LEQUAL);break;case 4:e.depthFunc(e.EQUAL);break;case 5:e.depthFunc(e.GEQUAL);break;case 6:e.depthFunc(e.GREATER);break;case 7:e.depthFunc(e.NOTEQUAL);break;default:e.depthFunc(e.LEQUAL)}a=t}},setLocked:function(e){n=e},setClear:function(t){o!==t&&(o=t,r&&(t=1-t),e.clearDepth(t))},reset:function(){n=!1,i=null,a=null,o=null,r=!1}}}function i(){let t=!1,n=null,r=null,i=null,a=null,o=null,s=null,c=null,l=null;return{setTest:function(n){t||(n?N(e.STENCIL_TEST):de(e.STENCIL_TEST))},setMask:function(r){n!==r&&!t&&(e.stencilMask(r),n=r)},setFunc:function(t,n,o){(r!==t||i!==n||a!==o)&&(e.stencilFunc(t,n,o),r=t,i=n,a=o)},setOp:function(t,n,r){(o!==t||s!==n||c!==r)&&(e.stencilOp(t,n,r),o=t,s=n,c=r)},setLocked:function(e){t=e},setClear:function(t){l!==t&&(e.clearStencil(t),l=t)},reset:function(){t=!1,n=null,r=null,i=null,a=null,o=null,s=null,c=null,l=null}}}let a=new n,o=new r,s=new i,c={},l=new WeakMap,u={},d={},f={},p=new WeakMap,m=[],h=null,g=!1,_=null,v=null,y=null,b=null,x=null,S=null,C=null,w=new W(0,0,0),T=0,E=!1,D=null,O=null,k=null,A=null,ee=null,te=e.getParameter(e.MAX_COMBINED_TEXTURE_IMAGE_UNITS),ne=!1,j=0,re=e.getParameter(e.VERSION);re.indexOf(`WebGL`)===-1?re.indexOf(`OpenGL ES`)!==-1&&(j=parseFloat(/^OpenGL ES (\d)/.exec(re)[1]),ne=j>=2):(j=parseFloat(/^WebGL (\d)/.exec(re)[1]),ne=j>=1);let M=null,ie={},ae=e.getParameter(e.SCISSOR_BOX),oe=e.getParameter(e.VIEWPORT),se=new $t().fromArray(ae),ce=new $t().fromArray(oe);function le(t,n,r,i){let a=new Uint8Array(4),o=e.createTexture();e.bindTexture(t,o),e.texParameteri(t,e.TEXTURE_MIN_FILTER,e.NEAREST),e.texParameteri(t,e.TEXTURE_MAG_FILTER,e.NEAREST);for(let o=0;o<r;o++)t===e.TEXTURE_3D||t===e.TEXTURE_2D_ARRAY?e.texImage3D(n,0,e.RGBA,1,1,i,0,e.RGBA,e.UNSIGNED_BYTE,a):e.texImage2D(n+o,0,e.RGBA,1,1,0,e.RGBA,e.UNSIGNED_BYTE,a);return o}let ue={};ue[e.TEXTURE_2D]=le(e.TEXTURE_2D,e.TEXTURE_2D,1),ue[e.TEXTURE_CUBE_MAP]=le(e.TEXTURE_CUBE_MAP,e.TEXTURE_CUBE_MAP_POSITIVE_X,6),ue[e.TEXTURE_2D_ARRAY]=le(e.TEXTURE_2D_ARRAY,e.TEXTURE_2D_ARRAY,1,1),ue[e.TEXTURE_3D]=le(e.TEXTURE_3D,e.TEXTURE_3D,1,1),a.setClear(0,0,0,1),o.setClear(1),s.setClear(0),N(e.DEPTH_TEST),o.setFunc(3),ye(!1),be(1),N(e.CULL_FACE),_e(0);function N(t){u[t]!==!0&&(e.enable(t),u[t]=!0)}function de(t){u[t]!==!1&&(e.disable(t),u[t]=!1)}function fe(t,n){return f[t]!==n&&(e.bindFramebuffer(t,n),f[t]=n,t===e.DRAW_FRAMEBUFFER&&(f[e.FRAMEBUFFER]=n),t===e.FRAMEBUFFER&&(f[e.DRAW_FRAMEBUFFER]=n),!0)}function pe(t,n){let r=m,i=!1;if(t){r=p.get(n),r===void 0&&(r=[],p.set(n,r));let a=t.textures;if(r.length!==a.length||r[0]!==e.COLOR_ATTACHMENT0){for(let t=0,n=a.length;t<n;t++)r[t]=e.COLOR_ATTACHMENT0+t;r.length=a.length,i=!0}}else r[0]!==e.BACK&&(r[0]=e.BACK,i=!0);i&&e.drawBuffers(r)}function me(t){return h!==t&&(e.useProgram(t),h=t,!0)}let he={100:e.FUNC_ADD,101:e.FUNC_SUBTRACT,102:e.FUNC_REVERSE_SUBTRACT};he[103]=e.MIN,he[104]=e.MAX;let ge={200:e.ZERO,201:e.ONE,202:e.SRC_COLOR,204:e.SRC_ALPHA,210:e.SRC_ALPHA_SATURATE,208:e.DST_COLOR,206:e.DST_ALPHA,203:e.ONE_MINUS_SRC_COLOR,205:e.ONE_MINUS_SRC_ALPHA,209:e.ONE_MINUS_DST_COLOR,207:e.ONE_MINUS_DST_ALPHA,211:e.CONSTANT_COLOR,212:e.ONE_MINUS_CONSTANT_COLOR,213:e.CONSTANT_ALPHA,214:e.ONE_MINUS_CONSTANT_ALPHA};function _e(t,n,r,i,a,o,s,c,l,u){if(t===0)g===!0&&(de(e.BLEND),g=!1);else if(g===!1&&(N(e.BLEND),g=!0),t!==5){if(t!==_||u!==E){if((v!==100||x!==100)&&(e.blendEquation(e.FUNC_ADD),v=100,x=100),u)switch(t){case 1:e.blendFuncSeparate(e.ONE,e.ONE_MINUS_SRC_ALPHA,e.ONE,e.ONE_MINUS_SRC_ALPHA);break;case 2:e.blendFunc(e.ONE,e.ONE);break;case 3:e.blendFuncSeparate(e.ZERO,e.ONE_MINUS_SRC_COLOR,e.ZERO,e.ONE);break;case 4:e.blendFuncSeparate(e.DST_COLOR,e.ONE_MINUS_SRC_ALPHA,e.ZERO,e.ONE);break;default:R(`WebGLState: Invalid blending: `,t)}else switch(t){case 1:e.blendFuncSeparate(e.SRC_ALPHA,e.ONE_MINUS_SRC_ALPHA,e.ONE,e.ONE_MINUS_SRC_ALPHA);break;case 2:e.blendFuncSeparate(e.SRC_ALPHA,e.ONE,e.ONE,e.ONE);break;case 3:R(`WebGLState: SubtractiveBlending requires material.premultipliedAlpha = true`);break;case 4:R(`WebGLState: MultiplyBlending requires material.premultipliedAlpha = true`);break;default:R(`WebGLState: Invalid blending: `,t)}y=null,b=null,S=null,C=null,w.set(0,0,0),T=0,_=t,E=u}}else a||=n,o||=r,s||=i,(n!==v||a!==x)&&(e.blendEquationSeparate(he[n],he[a]),v=n,x=a),(r!==y||i!==b||o!==S||s!==C)&&(e.blendFuncSeparate(ge[r],ge[i],ge[o],ge[s]),y=r,b=i,S=o,C=s),(c.equals(w)===!1||l!==T)&&(e.blendColor(c.r,c.g,c.b,l),w.copy(c),T=l),_=t,E=!1}function ve(t,n){t.side===2?de(e.CULL_FACE):N(e.CULL_FACE);let r=t.side===1;n&&(r=!r),ye(r),t.blending===1&&t.transparent===!1?_e(0):_e(t.blending,t.blendEquation,t.blendSrc,t.blendDst,t.blendEquationAlpha,t.blendSrcAlpha,t.blendDstAlpha,t.blendColor,t.blendAlpha,t.premultipliedAlpha),o.setFunc(t.depthFunc),o.setTest(t.depthTest),o.setMask(t.depthWrite),a.setMask(t.colorWrite);let i=t.stencilWrite;s.setTest(i),i&&(s.setMask(t.stencilWriteMask),s.setFunc(t.stencilFunc,t.stencilRef,t.stencilFuncMask),s.setOp(t.stencilFail,t.stencilZFail,t.stencilZPass)),Se(t.polygonOffset,t.polygonOffsetFactor,t.polygonOffsetUnits),t.alphaToCoverage===!0?N(e.SAMPLE_ALPHA_TO_COVERAGE):de(e.SAMPLE_ALPHA_TO_COVERAGE)}function ye(t){D!==t&&(t?e.frontFace(e.CW):e.frontFace(e.CCW),D=t)}function be(t){t===0?de(e.CULL_FACE):(N(e.CULL_FACE),t!==O&&(t===1?e.cullFace(e.BACK):t===2?e.cullFace(e.FRONT):e.cullFace(e.FRONT_AND_BACK))),O=t}function xe(t){t!==k&&(ne&&e.lineWidth(t),k=t)}function Se(t,n,r){t?(N(e.POLYGON_OFFSET_FILL),(A!==n||ee!==r)&&(A=n,ee=r,o.getReversed()&&(n=-n,r=-r),e.polygonOffset(n,r))):de(e.POLYGON_OFFSET_FILL)}function Ce(t){t?N(e.SCISSOR_TEST):de(e.SCISSOR_TEST)}function we(t){t===void 0&&(t=e.TEXTURE0+te-1),M!==t&&(e.activeTexture(t),M=t)}function Te(t,n,r){r===void 0&&(r=M===null?e.TEXTURE0+te-1:M);let i=ie[r];i===void 0&&(i={type:void 0,texture:void 0},ie[r]=i),(i.type!==t||i.texture!==n)&&(M!==r&&(e.activeTexture(r),M=r),e.bindTexture(t,n||ue[t]),i.type=t,i.texture=n)}function Ee(){let t=ie[M];t!==void 0&&t.type!==void 0&&(e.bindTexture(t.type,null),t.type=void 0,t.texture=void 0)}function De(){try{e.compressedTexImage2D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Oe(){try{e.compressedTexImage3D(...arguments)}catch(e){R(`WebGLState:`,e)}}function ke(){try{e.texSubImage2D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Ae(){try{e.texSubImage3D(...arguments)}catch(e){R(`WebGLState:`,e)}}function je(){try{e.compressedTexSubImage2D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Me(){try{e.compressedTexSubImage3D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Ne(){try{e.texStorage2D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Pe(){try{e.texStorage3D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Fe(){try{e.texImage2D(...arguments)}catch(e){R(`WebGLState:`,e)}}function P(){try{e.texImage3D(...arguments)}catch(e){R(`WebGLState:`,e)}}function Ie(t){return d[t]===void 0?e.getParameter(t):d[t]}function Le(t,n){d[t]!==n&&(e.pixelStorei(t,n),d[t]=n)}function Re(t){se.equals(t)===!1&&(e.scissor(t.x,t.y,t.z,t.w),se.copy(t))}function F(t){ce.equals(t)===!1&&(e.viewport(t.x,t.y,t.z,t.w),ce.copy(t))}function ze(t,n){let r=l.get(n);r===void 0&&(r=new WeakMap,l.set(n,r));let i=r.get(t);i===void 0&&(i=e.getUniformBlockIndex(n,t.name),e.uniformBlockBinding(n,i,i),r.set(t,i))}function I(t,n,r){let i=l.get(n).get(t);c[i]!==r&&(e.bindBufferBase(e.UNIFORM_BUFFER,i,r),c[i]=r)}function Be(){e.disable(e.BLEND),e.disable(e.CULL_FACE),e.disable(e.DEPTH_TEST),e.disable(e.POLYGON_OFFSET_FILL),e.disable(e.SCISSOR_TEST),e.disable(e.STENCIL_TEST),e.disable(e.SAMPLE_ALPHA_TO_COVERAGE),e.blendEquation(e.FUNC_ADD),e.blendFunc(e.ONE,e.ZERO),e.blendFuncSeparate(e.ONE,e.ZERO,e.ONE,e.ZERO),e.blendColor(0,0,0,0),e.colorMask(!0,!0,!0,!0),e.clearColor(0,0,0,0),e.depthMask(!0),e.depthFunc(e.LESS),o.setReversed(!1),e.clearDepth(1),e.stencilMask(4294967295),e.stencilFunc(e.ALWAYS,0,4294967295),e.stencilOp(e.KEEP,e.KEEP,e.KEEP),e.clearStencil(0),e.cullFace(e.BACK),e.frontFace(e.CCW),e.polygonOffset(0,0),e.activeTexture(e.TEXTURE0),e.bindFramebuffer(e.FRAMEBUFFER,null),e.bindFramebuffer(e.DRAW_FRAMEBUFFER,null),e.bindFramebuffer(e.READ_FRAMEBUFFER,null),e.useProgram(null),e.lineWidth(1),e.scissor(0,0,e.canvas.width,e.canvas.height),e.viewport(0,0,e.canvas.width,e.canvas.height),e.pixelStorei(e.PACK_ALIGNMENT,4),e.pixelStorei(e.UNPACK_ALIGNMENT,4),e.pixelStorei(e.UNPACK_FLIP_Y_WEBGL,!1),e.pixelStorei(e.UNPACK_PREMULTIPLY_ALPHA_WEBGL,!1),e.pixelStorei(e.UNPACK_COLORSPACE_CONVERSION_WEBGL,e.BROWSER_DEFAULT_WEBGL),e.pixelStorei(e.PACK_ROW_LENGTH,0),e.pixelStorei(e.PACK_SKIP_PIXELS,0),e.pixelStorei(e.PACK_SKIP_ROWS,0),e.pixelStorei(e.UNPACK_ROW_LENGTH,0),e.pixelStorei(e.UNPACK_IMAGE_HEIGHT,0),e.pixelStorei(e.UNPACK_SKIP_PIXELS,0),e.pixelStorei(e.UNPACK_SKIP_ROWS,0),e.pixelStorei(e.UNPACK_SKIP_IMAGES,0),u={},d={},M=null,ie={},f={},c={},p=new WeakMap,m=[],h=null,g=!1,_=null,v=null,y=null,b=null,x=null,S=null,C=null,w=new W(0,0,0),T=0,E=!1,D=null,O=null,k=null,A=null,ee=null,se.set(0,0,e.canvas.width,e.canvas.height),ce.set(0,0,e.canvas.width,e.canvas.height),a.reset(),o.reset(),s.reset()}return{buffers:{color:a,depth:o,stencil:s},enable:N,disable:de,bindFramebuffer:fe,drawBuffers:pe,useProgram:me,setBlending:_e,setMaterial:ve,setFlipSided:ye,setCullFace:be,setLineWidth:xe,setPolygonOffset:Se,setScissorTest:Ce,activeTexture:we,bindTexture:Te,unbindTexture:Ee,compressedTexImage2D:De,compressedTexImage3D:Oe,texImage2D:Fe,texImage3D:P,pixelStorei:Le,getParameter:Ie,updateUBOMapping:ze,uniformBlockBinding:I,texStorage2D:Ne,texStorage3D:Pe,texSubImage2D:ke,texSubImage3D:Ae,compressedTexSubImage2D:je,compressedTexSubImage3D:Me,scissor:Re,viewport:F,reset:Be}}function Td(e,u,d,f,p,m,h){let g=u.has(`WEBGL_multisampled_render_to_texture`)?u.get(`WEBGL_multisampled_render_to_texture`):null,_=typeof navigator>`u`?!1:/OculusBrowser/g.test(navigator.userAgent),v=new B,y=new WeakMap,b=new Set,x,S=new WeakMap,C=new Set,w=new FinalizationRegistry(e=>C.delete(e)),T=!1;try{T=typeof OffscreenCanvas<`u`&&new OffscreenCanvas(1,1).getContext(`2d`)!==null}catch{}function E(e,t){return T?new OffscreenCanvas(e,t):Qe(`canvas`)}function O(e,t,n){let r=1,i=Be(e);if((i.width>n||i.height>n)&&(r=n/Math.max(i.width,i.height)),r<1){if(typeof HTMLImageElement<`u`&&e instanceof HTMLImageElement||typeof HTMLCanvasElement<`u`&&e instanceof HTMLCanvasElement||typeof ImageBitmap<`u`&&e instanceof ImageBitmap||typeof VideoFrame<`u`&&e instanceof VideoFrame){let n=Math.floor(r*i.width),a=Math.floor(r*i.height);x===void 0&&(x=E(n,a));let o=t?E(n,a):x;return o.width=n,o.height=a,o.getContext(`2d`).drawImage(e,0,0,n,a),L(`WebGLRenderer: Texture has been resized from (`+i.width+`x`+i.height+`) to (`+n+`x`+a+`).`),o}return`data`in e&&L(`WebGLRenderer: Image in DataTexture is too big (`+i.width+`x`+i.height+`).`),e}return e}function k(e){return e.generateMipmaps}function A(t){e.generateMipmap(t)}function ee(t){return t.isWebGLCubeRenderTarget?e.TEXTURE_CUBE_MAP:t.isWebGL3DRenderTarget?e.TEXTURE_3D:t.isWebGLArrayRenderTarget||t.isCompressedArrayTexture?e.TEXTURE_2D_ARRAY:e.TEXTURE_2D}function te(t,n,r,i,a,o=!1){if(t!==null){if(e[t]!==void 0)return e[t];L(`WebGLRenderer: Attempt to use non-existing WebGL internal format '`+t+`'`)}let s;i&&(s=u.get(`EXT_texture_norm16`),s||L(`WebGLRenderer: Unable to use normalized textures without EXT_texture_norm16 extension`));let c=n;if(n===e.RED&&(r===e.FLOAT&&(c=e.R32F),r===e.HALF_FLOAT&&(c=e.R16F),r===e.UNSIGNED_BYTE&&(c=e.R8),r===e.UNSIGNED_SHORT&&s&&(c=s.R16_EXT),r===e.SHORT&&s&&(c=s.R16_SNORM_EXT)),n===e.RED_INTEGER&&(r===e.UNSIGNED_BYTE&&(c=e.R8UI),r===e.UNSIGNED_SHORT&&(c=e.R16UI),r===e.UNSIGNED_INT&&(c=e.R32UI),r===e.BYTE&&(c=e.R8I),r===e.SHORT&&(c=e.R16I),r===e.INT&&(c=e.R32I)),n===e.RG&&(r===e.FLOAT&&(c=e.RG32F),r===e.HALF_FLOAT&&(c=e.RG16F),r===e.UNSIGNED_BYTE&&(c=e.RG8),r===e.UNSIGNED_SHORT&&s&&(c=s.RG16_EXT),r===e.SHORT&&s&&(c=s.RG16_SNORM_EXT)),n===e.RG_INTEGER&&(r===e.UNSIGNED_BYTE&&(c=e.RG8UI),r===e.UNSIGNED_SHORT&&(c=e.RG16UI),r===e.UNSIGNED_INT&&(c=e.RG32UI),r===e.BYTE&&(c=e.RG8I),r===e.SHORT&&(c=e.RG16I),r===e.INT&&(c=e.RG32I)),n===e.RGB_INTEGER&&(r===e.UNSIGNED_BYTE&&(c=e.RGB8UI),r===e.UNSIGNED_SHORT&&(c=e.RGB16UI),r===e.UNSIGNED_INT&&(c=e.RGB32UI),r===e.BYTE&&(c=e.RGB8I),r===e.SHORT&&(c=e.RGB16I),r===e.INT&&(c=e.RGB32I)),n===e.RGBA_INTEGER&&(r===e.UNSIGNED_BYTE&&(c=e.RGBA8UI),r===e.UNSIGNED_SHORT&&(c=e.RGBA16UI),r===e.UNSIGNED_INT&&(c=e.RGBA32UI),r===e.BYTE&&(c=e.RGBA8I),r===e.SHORT&&(c=e.RGBA16I),r===e.INT&&(c=e.RGBA32I)),n===e.RGB&&(r===e.UNSIGNED_SHORT&&s&&(c=s.RGB16_EXT),r===e.SHORT&&s&&(c=s.RGB16_SNORM_EXT),r===e.UNSIGNED_INT_5_9_9_9_REV&&(c=e.RGB9_E5),r===e.UNSIGNED_INT_10F_11F_11F_REV&&(c=e.R11F_G11F_B10F)),n===e.RGBA){let t=o?We:Ht.getTransfer(a);r===e.FLOAT&&(c=e.RGBA32F),r===e.HALF_FLOAT&&(c=e.RGBA16F),r===e.UNSIGNED_BYTE&&(c=t===`srgb`?e.SRGB8_ALPHA8:e.RGBA8),r===e.UNSIGNED_SHORT&&s&&(c=s.RGBA16_EXT),r===e.SHORT&&s&&(c=s.RGBA16_SNORM_EXT),r===e.UNSIGNED_SHORT_4_4_4_4&&(c=e.RGBA4),r===e.UNSIGNED_SHORT_5_5_5_1&&(c=e.RGB5_A1)}return(c===e.R16F||c===e.R32F||c===e.RG16F||c===e.RG32F||c===e.RGBA16F||c===e.RGBA32F)&&u.get(`EXT_color_buffer_float`),c}function ne(t,n){let r;return t?n===null||n===1014||n===1020?r=e.DEPTH24_STENCIL8:n===1015?r=e.DEPTH32F_STENCIL8:n===1012&&(r=e.DEPTH24_STENCIL8,L(`DepthTexture: 16 bit depth attachment is not supported with stencil. Using 24-bit attachment.`)):n===null||n===1014||n===1020?r=e.DEPTH_COMPONENT24:n===1015?r=e.DEPTH_COMPONENT32F:n===1012&&(r=e.DEPTH_COMPONENT16),r}function j(e,t){return k(e)===!0||e.isFramebufferTexture&&e.minFilter!==1003&&e.minFilter!==1006?Math.log2(Math.max(t.width,t.height))+1:e.mipmaps.length>0?e.mipmaps.length:e.isCompressedTexture&&Array.isArray(e.image)?t.mipmaps.length:1}function re(e){let t=new WeakRef(e);f.get(e).__ref=t,C.add(t),w.register(e,t,t)}function M(e){let t=f.get(e).__ref;t!==void 0&&(C.delete(t),w.unregister(t))}function ie(e){oe(e.target)}function ae(e){se(e.target)}function oe(e){e.removeEventListener(`dispose`,ie),M(e),le(e),e.isVideoTexture&&y.delete(e),e.isHTMLTexture&&b.delete(e)}function se(e){e.removeEventListener(`dispose`,ae),M(e),N(e)}function ce(){for(let e of C){let t=e.deref();t!==void 0&&(t.isRenderTarget===!0?se(t):oe(t))}C.clear(),b.clear()}function le(e){let t=f.get(e);if(t.__webglInit===void 0)return;let n=e.source,r=S.get(n);if(r){let i=r[t.__cacheKey];i.usedTimes--,i.usedTimes===0&&ue(e),Object.keys(r).length===0&&S.delete(n)}f.remove(e)}function ue(t){let n=f.get(t);e.deleteTexture(n.__webglTexture);let r=t.source,i=S.get(r);delete i[n.__cacheKey],h.memory.textures--}function N(t){let n=f.get(t);n.__depthDisposeCallback&&n.__depthDisposeCallback();let r=t.depthTexture;if(r&&r.renderTarget===t&&oe(r),t.isWebGLCubeRenderTarget)for(let t=0;t<6;t++){if(Array.isArray(n.__webglFramebuffer[t]))for(let r=0;r<n.__webglFramebuffer[t].length;r++)e.deleteFramebuffer(n.__webglFramebuffer[t][r]);else e.deleteFramebuffer(n.__webglFramebuffer[t]);n.__webglDepthbuffer&&e.deleteRenderbuffer(n.__webglDepthbuffer[t])}else{if(Array.isArray(n.__webglFramebuffer))for(let t=0;t<n.__webglFramebuffer.length;t++)e.deleteFramebuffer(n.__webglFramebuffer[t]);else e.deleteFramebuffer(n.__webglFramebuffer);if(n.__webglDepthbuffer&&e.deleteRenderbuffer(n.__webglDepthbuffer),n.__webglMultisampledFramebuffer&&e.deleteFramebuffer(n.__webglMultisampledFramebuffer),n.__webglColorRenderbuffer)for(let t=0;t<n.__webglColorRenderbuffer.length;t++)n.__webglColorRenderbuffer[t]&&e.deleteRenderbuffer(n.__webglColorRenderbuffer[t]);n.__webglDepthRenderbuffer&&e.deleteRenderbuffer(n.__webglDepthRenderbuffer)}let i=t.textures;for(let t=0,n=i.length;t<n;t++){let n=f.get(i[t]);n.__webglTexture&&(e.deleteTexture(n.__webglTexture),h.memory.textures--),f.remove(i[t])}f.remove(t)}let de=0;function fe(){de=0}function pe(){return de}function me(e){de=e}function he(){let e=de;return e>=p.maxTextures&&L(`WebGLTextures: Trying to use `+(e+1)+` texture units while this GPU supports only `+p.maxTextures),de+=1,e}function ge(e){let t=[];return t.push(e.wrapS),t.push(e.wrapT),t.push(e.wrapR||0),t.push(e.magFilter),t.push(e.minFilter),t.push(e.anisotropy),t.push(e.internalFormat),t.push(e.format),t.push(e.type),t.push(e.generateMipmaps),t.push(e.mipmapsAutoUpdate),t.push(e.premultiplyAlpha),t.push(e.flipY),t.push(e.unpackAlignment),t.push(e.colorSpace),t.join()}function _e(t,n){let r=f.get(t);if(t.isVideoTexture&&ze(t),t.isRenderTargetTexture===!1&&t.isExternalTexture!==!0&&t.version>0&&r.__version!==t.version){let e=t.image;if(e===null)L(`WebGLRenderer: Texture marked for update but no image data found.`);else if(e.complete===!1)L(`WebGLRenderer: Texture marked for update but image is incomplete`);else{Oe(r,t,n);return}}else t.isExternalTexture&&(r.__webglTexture=t.sourceTexture?t.sourceTexture:null);d.bindTexture(e.TEXTURE_2D,r.__webglTexture,e.TEXTURE0+n)}function ve(t,n){let r=f.get(t);t.isRenderTargetTexture===!1&&t.version>0&&r.__version!==t.version?Oe(r,t,n):(t.isExternalTexture&&(r.__webglTexture=t.sourceTexture?t.sourceTexture:null),d.bindTexture(e.TEXTURE_2D_ARRAY,r.__webglTexture,e.TEXTURE0+n))}function ye(t,n){let r=f.get(t);t.isRenderTargetTexture===!1&&t.version>0&&r.__version!==t.version?Oe(r,t,n):d.bindTexture(e.TEXTURE_3D,r.__webglTexture,e.TEXTURE0+n)}function be(t,n){let r=f.get(t);t.version>0&&r.__version!==t.version?ke(r,t,n):d.bindTexture(e.TEXTURE_CUBE_MAP,r.__webglTexture,e.TEXTURE0+n)}let xe={[t]:e.REPEAT,[n]:e.CLAMP_TO_EDGE,[r]:e.MIRRORED_REPEAT},Se={[i]:e.NEAREST,[a]:e.NEAREST_MIPMAP_NEAREST,[o]:e.NEAREST_MIPMAP_LINEAR,[s]:e.LINEAR,[c]:e.LINEAR_MIPMAP_NEAREST,[l]:e.LINEAR_MIPMAP_LINEAR},Ce={512:e.NEVER,519:e.ALWAYS,513:e.LESS,515:e.LEQUAL,514:e.EQUAL,518:e.GEQUAL,516:e.GREATER,517:e.NOTEQUAL};function we(t,n){if(n.type===1015&&u.has(`OES_texture_float_linear`)===!1&&(n.magFilter===1006||n.magFilter===1007||n.magFilter===1005||n.magFilter===1008||n.minFilter===1006||n.minFilter===1007||n.minFilter===1005||n.minFilter===1008)&&L(`WebGLRenderer: Unable to use linear filtering with floating point textures. OES_texture_float_linear not supported on this device.`),e.texParameteri(t,e.TEXTURE_WRAP_S,xe[n.wrapS]),e.texParameteri(t,e.TEXTURE_WRAP_T,xe[n.wrapT]),(t===e.TEXTURE_3D||t===e.TEXTURE_2D_ARRAY)&&e.texParameteri(t,e.TEXTURE_WRAP_R,xe[n.wrapR]),e.texParameteri(t,e.TEXTURE_MAG_FILTER,Se[n.magFilter]),e.texParameteri(t,e.TEXTURE_MIN_FILTER,Se[n.minFilter]),n.compareFunction&&(e.texParameteri(t,e.TEXTURE_COMPARE_MODE,e.COMPARE_REF_TO_TEXTURE),e.texParameteri(t,e.TEXTURE_COMPARE_FUNC,Ce[n.compareFunction])),u.has(`EXT_texture_filter_anisotropic`)===!0){if(n.magFilter===1003||n.minFilter!==1005&&n.minFilter!==1008||n.type===1015&&u.has(`OES_texture_float_linear`)===!1)return;if(n.anisotropy>1||f.get(n).__currentAnisotropy){let r=u.get(`EXT_texture_filter_anisotropic`);e.texParameterf(t,r.TEXTURE_MAX_ANISOTROPY_EXT,Math.min(n.anisotropy,p.getMaxAnisotropy())),f.get(n).__currentAnisotropy=n.anisotropy}}}function Te(t,n){let r=!1;t.__webglInit===void 0&&(t.__webglInit=!0,n.addEventListener(`dispose`,ie),re(n));let i=n.source,a=S.get(i);a===void 0&&(a={},S.set(i,a));let o=ge(n);if(o!==t.__cacheKey){a[o]===void 0&&(a[o]={texture:e.createTexture(),usedTimes:0},h.memory.textures++,r=!0),a[o].usedTimes++;let i=a[t.__cacheKey];i!==void 0&&(a[t.__cacheKey].usedTimes--,i.usedTimes===0&&ue(n)),t.__cacheKey=o,t.__webglTexture=a[o].texture}return r}function Ee(e,t,n){return Math.floor(Math.floor(e/n)/t)}function De(t,n,r,i){let a=t.updateRanges;if(a.length===0)d.texSubImage2D(e.TEXTURE_2D,0,0,0,n.width,n.height,r,i,n.data);else{a.sort((e,t)=>e.start-t.start);let o=0;for(let e=1;e<a.length;e++){let t=a[o],r=a[e],i=t.start+t.count,s=Ee(r.start,n.width,4),c=Ee(t.start,n.width,4);r.start<=i+1&&s===c&&Ee(r.start+r.count-1,n.width,4)===s?t.count=Math.max(t.count,r.start+r.count-t.start):(++o,a[o]=r)}a.length=o+1;let s=d.getParameter(e.UNPACK_ROW_LENGTH),c=d.getParameter(e.UNPACK_SKIP_PIXELS),l=d.getParameter(e.UNPACK_SKIP_ROWS);d.pixelStorei(e.UNPACK_ROW_LENGTH,n.width);for(let t=0,o=a.length;t<o;t++){let o=a[t],s=Math.floor(o.start/4),c=Math.ceil(o.count/4),l=s%n.width,u=Math.floor(s/n.width),f=c;d.pixelStorei(e.UNPACK_SKIP_PIXELS,l),d.pixelStorei(e.UNPACK_SKIP_ROWS,u),d.texSubImage2D(e.TEXTURE_2D,0,l,u,f,1,r,i,n.data)}t.clearUpdateRanges(),d.pixelStorei(e.UNPACK_ROW_LENGTH,s),d.pixelStorei(e.UNPACK_SKIP_PIXELS,c),d.pixelStorei(e.UNPACK_SKIP_ROWS,l)}}function Oe(t,n,r){let i=e.TEXTURE_2D;(n.isDataArrayTexture||n.isCompressedArrayTexture)&&(i=e.TEXTURE_2D_ARRAY),n.isData3DTexture&&(i=e.TEXTURE_3D);let a=Te(t,n),o=n.source;d.bindTexture(i,t.__webglTexture,e.TEXTURE0+r);let s=f.get(o);if(o.version!==s.__version||a===!0){if(d.activeTexture(e.TEXTURE0+r),!(typeof ImageBitmap<`u`&&n.image instanceof ImageBitmap)){let t=Ht.getPrimaries(Ht.workingColorSpace),r=n.colorSpace===``?null:Ht.getPrimaries(n.colorSpace),i=n.colorSpace===``||t===r?e.NONE:e.BROWSER_DEFAULT_WEBGL;d.pixelStorei(e.UNPACK_FLIP_Y_WEBGL,n.flipY),d.pixelStorei(e.UNPACK_PREMULTIPLY_ALPHA_WEBGL,n.premultiplyAlpha),d.pixelStorei(e.UNPACK_COLORSPACE_CONVERSION_WEBGL,i)}d.pixelStorei(e.UNPACK_ALIGNMENT,n.unpackAlignment);let t=O(n.image,!1,p.maxTextureSize);t=I(n,t);let c=m.convert(n.format,n.colorSpace),l=m.convert(n.type),u=te(n.internalFormat,c,l,n.normalized,n.colorSpace,n.isVideoTexture);we(i,n);let f,h=n.mipmaps,g=n.isVideoTexture!==!0,_=s.__version===void 0||a===!0,v=o.dataReady,y=j(n,t);if(n.isDepthTexture)u=ne(n.format===D,n.type),_&&(g?d.texStorage2D(e.TEXTURE_2D,1,u,t.width,t.height):d.texImage2D(e.TEXTURE_2D,0,u,t.width,t.height,0,c,l,null));else if(n.isDataTexture){if(h.length>0){g&&_&&d.texStorage2D(e.TEXTURE_2D,y,u,h[0].width,h[0].height);for(let t=0,n=h.length;t<n;t++)f=h[t],g?v&&d.texSubImage2D(e.TEXTURE_2D,t,0,0,f.width,f.height,c,l,f.data):d.texImage2D(e.TEXTURE_2D,t,u,f.width,f.height,0,c,l,f.data);n.generateMipmaps=!1}else g?(_&&d.texStorage2D(e.TEXTURE_2D,y,u,t.width,t.height),v&&De(n,t,c,l)):d.texImage2D(e.TEXTURE_2D,0,u,t.width,t.height,0,c,l,t.data)}else if(n.isCompressedTexture){if(n.isCompressedArrayTexture){g&&_&&d.texStorage3D(e.TEXTURE_2D_ARRAY,y,u,h[0].width,h[0].height,t.depth);for(let r=0,i=h.length;r<i;r++)if(f=h[r],n.format!==1023){if(c!==null){if(g){if(v){if(n.layerUpdates.size>0){let t=Ec(f.width,f.height,n.format,n.type);for(let i of n.layerUpdates){let n=f.data.subarray(i*t/f.data.BYTES_PER_ELEMENT,(i+1)*t/f.data.BYTES_PER_ELEMENT);d.compressedTexSubImage3D(e.TEXTURE_2D_ARRAY,r,0,0,i,f.width,f.height,1,c,n)}}else d.compressedTexSubImage3D(e.TEXTURE_2D_ARRAY,r,0,0,0,f.width,f.height,t.depth,c,f.data)}}else d.compressedTexImage3D(e.TEXTURE_2D_ARRAY,r,u,f.width,f.height,t.depth,0,f.data,0,0)}else L(`WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()`)}else g?v&&d.texSubImage3D(e.TEXTURE_2D_ARRAY,r,0,0,0,f.width,f.height,t.depth,c,l,f.data):d.texImage3D(e.TEXTURE_2D_ARRAY,r,u,f.width,f.height,t.depth,0,c,l,f.data);n.layerUpdates.size>0&&n.clearLayerUpdates()}else{g&&_&&d.texStorage2D(e.TEXTURE_2D,y,u,h[0].width,h[0].height);for(let t=0,r=h.length;t<r;t++)f=h[t],n.format===1023?g?v&&d.texSubImage2D(e.TEXTURE_2D,t,0,0,f.width,f.height,c,l,f.data):d.texImage2D(e.TEXTURE_2D,t,u,f.width,f.height,0,c,l,f.data):c===null?L(`WebGLRenderer: Attempt to load unsupported compressed texture format in .uploadTexture()`):g?v&&d.compressedTexSubImage2D(e.TEXTURE_2D,t,0,0,f.width,f.height,c,f.data):d.compressedTexImage2D(e.TEXTURE_2D,t,u,f.width,f.height,0,f.data)}}else if(n.isDataArrayTexture){if(g){if(_&&d.texStorage3D(e.TEXTURE_2D_ARRAY,y,u,t.width,t.height,t.depth),v){if(n.layerUpdates.size>0){let r=Ec(t.width,t.height,n.format,n.type);for(let i of n.layerUpdates){let n=t.data.subarray(i*r/t.data.BYTES_PER_ELEMENT,(i+1)*r/t.data.BYTES_PER_ELEMENT);d.texSubImage3D(e.TEXTURE_2D_ARRAY,0,0,0,i,t.width,t.height,1,c,l,n)}n.clearLayerUpdates()}else d.texSubImage3D(e.TEXTURE_2D_ARRAY,0,0,0,0,t.width,t.height,t.depth,c,l,t.data)}}else d.texImage3D(e.TEXTURE_2D_ARRAY,0,u,t.width,t.height,t.depth,0,c,l,t.data)}else if(n.isData3DTexture)g?(_&&d.texStorage3D(e.TEXTURE_3D,y,u,t.width,t.height,t.depth),v&&d.texSubImage3D(e.TEXTURE_3D,0,0,0,0,t.width,t.height,t.depth,c,l,t.data)):d.texImage3D(e.TEXTURE_3D,0,u,t.width,t.height,t.depth,0,c,l,t.data);else if(n.isFramebufferTexture){if(_){if(g)d.texStorage2D(e.TEXTURE_2D,y,u,t.width,t.height);else{let n=t.width,r=t.height;for(let t=0;t<y;t++)d.texImage2D(e.TEXTURE_2D,t,u,n,r,0,c,l,null),n>>=1,r>>=1}}}else if(n.isHTMLTexture){if(`texElementImage2D`in e){let r=e.canvas;if(r.hasAttribute(`layoutsubtree`)||r.setAttribute(`layoutsubtree`,`true`),t.parentNode!==r){r.appendChild(t),b.add(n),r.onpaint=e=>{let t=e.changedElements;for(let e of b)t.includes(e.image)&&(e.needsUpdate=!0)},r.requestPaint();return}if(e.texElementImage2D.length===3)e.texElementImage2D(e.TEXTURE_2D,e.RGBA8,t);else{let n=e.RGBA,r=e.RGBA,i=e.UNSIGNED_BYTE;e.texElementImage2D(e.TEXTURE_2D,0,n,r,i,t)}e.texParameteri(e.TEXTURE_2D,e.TEXTURE_MIN_FILTER,e.LINEAR),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_S,e.CLAMP_TO_EDGE),e.texParameteri(e.TEXTURE_2D,e.TEXTURE_WRAP_T,e.CLAMP_TO_EDGE)}}else if(h.length>0){if(g&&_){let t=Be(h[0]);d.texStorage2D(e.TEXTURE_2D,y,u,t.width,t.height)}for(let t=0,n=h.length;t<n;t++)f=h[t],g?v&&d.texSubImage2D(e.TEXTURE_2D,t,0,0,c,l,f):d.texImage2D(e.TEXTURE_2D,t,u,c,l,f);n.generateMipmaps=!1}else if(g){if(_){let n=Be(t);d.texStorage2D(e.TEXTURE_2D,y,u,n.width,n.height)}v&&d.texSubImage2D(e.TEXTURE_2D,0,0,0,c,l,t)}else d.texImage2D(e.TEXTURE_2D,0,u,c,l,t);k(n)&&n.mipmapsAutoUpdate===!0&&A(i),s.__version=o.version,n.onUpdate&&n.onUpdate(n)}t.__version=n.version}function ke(t,n,r){if(n.image.length!==6)return;let i=Te(t,n),a=n.source;d.bindTexture(e.TEXTURE_CUBE_MAP,t.__webglTexture,e.TEXTURE0+r);let o=f.get(a);if(a.version!==o.__version||i===!0){d.activeTexture(e.TEXTURE0+r);let t=Ht.getPrimaries(Ht.workingColorSpace),s=n.colorSpace===``?null:Ht.getPrimaries(n.colorSpace),c=n.colorSpace===``||t===s?e.NONE:e.BROWSER_DEFAULT_WEBGL;d.pixelStorei(e.UNPACK_FLIP_Y_WEBGL,n.flipY),d.pixelStorei(e.UNPACK_PREMULTIPLY_ALPHA_WEBGL,n.premultiplyAlpha),d.pixelStorei(e.UNPACK_ALIGNMENT,n.unpackAlignment),d.pixelStorei(e.UNPACK_COLORSPACE_CONVERSION_WEBGL,c);let l=n.isCompressedTexture||n.image[0].isCompressedTexture,u=n.image[0]&&n.image[0].isDataTexture,f=[];for(let e=0;e<6;e++)!l&&!u?f[e]=O(n.image[e],!0,p.maxCubemapSize):f[e]=u?n.image[e].image:n.image[e],f[e]=I(n,f[e]);let h=f[0],g=m.convert(n.format,n.colorSpace),_=m.convert(n.type),v=te(n.internalFormat,g,_,n.normalized,n.colorSpace),y=n.isVideoTexture!==!0,b=o.__version===void 0||i===!0,x=a.dataReady,S=j(n,h);we(e.TEXTURE_CUBE_MAP,n);let C;if(n.isDepthTexture){if(v=ne(n.format===D,n.type),b){if(y)d.texStorage2D(e.TEXTURE_CUBE_MAP,1,v,h.width,h.height);else for(let t=0;t<6;t++)d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,0,v,h.width,h.height,0,g,_,null)}}else if(l){y&&b&&d.texStorage2D(e.TEXTURE_CUBE_MAP,S,v,h.width,h.height);for(let t=0;t<6;t++){C=f[t].mipmaps;for(let r=0;r<C.length;r++){let i=C[r];n.format===1023?y?x&&d.texSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,r,0,0,i.width,i.height,g,_,i.data):d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,r,v,i.width,i.height,0,g,_,i.data):g===null?L(`WebGLRenderer: Attempt to load unsupported compressed texture format in .setTextureCube()`):y?x&&d.compressedTexSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,r,0,0,i.width,i.height,g,i.data):d.compressedTexImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,r,v,i.width,i.height,0,i.data)}}}else{if(C=n.mipmaps,y&&b){C.length>0&&S++;let t=Be(f[0]);d.texStorage2D(e.TEXTURE_CUBE_MAP,S,v,t.width,t.height)}for(let t=0;t<6;t++)if(u){y?x&&d.texSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,0,0,0,f[t].width,f[t].height,g,_,f[t].data):d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,0,v,f[t].width,f[t].height,0,g,_,f[t].data);for(let n=0;n<C.length;n++){let r=C[n].image[t].image;y?x&&d.texSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,n+1,0,0,r.width,r.height,g,_,r.data):d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,n+1,v,r.width,r.height,0,g,_,r.data)}}else{y?x&&d.texSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,0,0,0,g,_,f[t]):d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,0,v,g,_,f[t]);for(let n=0;n<C.length;n++){let r=C[n];y?x&&d.texSubImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,n+1,0,0,g,_,r.image[t]):d.texImage2D(e.TEXTURE_CUBE_MAP_POSITIVE_X+t,n+1,v,g,_,r.image[t])}}}k(n)&&n.mipmapsAutoUpdate===!0&&A(e.TEXTURE_CUBE_MAP),o.__version=a.version,n.onUpdate&&n.onUpdate(n)}t.__version=n.version}function Ae(t,n,r,i,a,o){let s=m.convert(r.format,r.colorSpace),c=m.convert(r.type),l=te(r.internalFormat,s,c,r.normalized,r.colorSpace),u=f.get(n),p=f.get(r);if(p.__renderTarget=n,!u.__hasExternalTextures){let t=Math.max(1,n.width>>o),r=Math.max(1,n.height>>o);a===e.TEXTURE_3D||a===e.TEXTURE_2D_ARRAY?d.texImage3D(a,o,l,t,r,n.depth,0,s,c,null):d.texImage2D(a,o,l,t,r,0,s,c,null)}d.bindFramebuffer(e.FRAMEBUFFER,t),F(n)?g.framebufferTexture2DMultisampleEXT(e.FRAMEBUFFER,i,a,p.__webglTexture,0,Re(n)):(a===e.TEXTURE_2D||a>=e.TEXTURE_CUBE_MAP_POSITIVE_X&&a<=e.TEXTURE_CUBE_MAP_NEGATIVE_Z)&&e.framebufferTexture2D(e.FRAMEBUFFER,i,a,p.__webglTexture,o),d.bindFramebuffer(e.FRAMEBUFFER,null)}function je(t,n,r){if(e.bindRenderbuffer(e.RENDERBUFFER,t),n.depthBuffer){let i=n.depthTexture,a=i&&i.isDepthTexture?i.type:null,o=ne(n.stencilBuffer,a),s=n.stencilBuffer?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT;F(n)?g.renderbufferStorageMultisampleEXT(e.RENDERBUFFER,Re(n),o,n.width,n.height):r?e.renderbufferStorageMultisample(e.RENDERBUFFER,Re(n),o,n.width,n.height):e.renderbufferStorage(e.RENDERBUFFER,o,n.width,n.height),e.framebufferRenderbuffer(e.FRAMEBUFFER,s,e.RENDERBUFFER,t)}else{let t=n.textures;for(let i=0;i<t.length;i++){let a=t[i],o=m.convert(a.format,a.colorSpace),s=m.convert(a.type),c=te(a.internalFormat,o,s,a.normalized,a.colorSpace);F(n)?g.renderbufferStorageMultisampleEXT(e.RENDERBUFFER,Re(n),c,n.width,n.height):r?e.renderbufferStorageMultisample(e.RENDERBUFFER,Re(n),c,n.width,n.height):e.renderbufferStorage(e.RENDERBUFFER,c,n.width,n.height)}}e.bindRenderbuffer(e.RENDERBUFFER,null)}function Me(t,n,r){let i=n.isWebGLCubeRenderTarget===!0;if(d.bindFramebuffer(e.FRAMEBUFFER,t),!(n.depthTexture&&n.depthTexture.isDepthTexture))throw Error(`THREE.WebGLTextures: renderTarget.depthTexture must be an instance of THREE.DepthTexture.`);let a=f.get(n.depthTexture);a.__renderTarget=n;let o=i?n.depthTexture.image[0]:n.depthTexture.image;(!a.__webglTexture||o.width!==n.width||o.height!==n.height)&&(o.width=n.width,o.height=n.height,n.depthTexture.needsUpdate=!0),i?be(n.depthTexture,0):_e(n.depthTexture,0);let s=a.__webglTexture,c=Re(n),l=i?e.TEXTURE_CUBE_MAP_POSITIVE_X+r:e.TEXTURE_2D,u=n.depthTexture.format===1027?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT;if(n.depthTexture.format===1026)F(n)?g.framebufferTexture2DMultisampleEXT(e.FRAMEBUFFER,u,l,s,0,c):e.framebufferTexture2D(e.FRAMEBUFFER,u,l,s,0);else if(n.depthTexture.format===1027)F(n)?g.framebufferTexture2DMultisampleEXT(e.FRAMEBUFFER,u,l,s,0,c):e.framebufferTexture2D(e.FRAMEBUFFER,u,l,s,0);else throw Error(`THREE.WebGLTextures: Unknown depthTexture format.`)}function Ne(t){let n=f.get(t),r=t.isWebGLCubeRenderTarget===!0;if(n.__boundDepthTexture!==t.depthTexture){let e=t.depthTexture;if(n.__depthDisposeCallback&&n.__depthDisposeCallback(),e){let t=()=>{delete n.__boundDepthTexture,delete n.__depthDisposeCallback,e.removeEventListener(`dispose`,t)};e.addEventListener(`dispose`,t),n.__depthDisposeCallback=t}n.__boundDepthTexture=e}if(t.depthTexture&&!n.__autoAllocateDepthBuffer){if(r)for(let e=0;e<6;e++)Me(n.__webglFramebuffer[e],t,e);else t.texture.mipmaps.length>0?Me(n.__webglFramebuffer[0],t,0):Me(n.__webglFramebuffer,t,0)}else if(r){n.__webglDepthbuffer=[];for(let r=0;r<6;r++)if(d.bindFramebuffer(e.FRAMEBUFFER,n.__webglFramebuffer[r]),n.__webglDepthbuffer[r]===void 0)n.__webglDepthbuffer[r]=e.createRenderbuffer(),je(n.__webglDepthbuffer[r],t,!1);else{let i=t.stencilBuffer?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT,a=n.__webglDepthbuffer[r];e.bindRenderbuffer(e.RENDERBUFFER,a),e.framebufferRenderbuffer(e.FRAMEBUFFER,i,e.RENDERBUFFER,a)}}else if(t.texture.mipmaps.length>0?d.bindFramebuffer(e.FRAMEBUFFER,n.__webglFramebuffer[0]):d.bindFramebuffer(e.FRAMEBUFFER,n.__webglFramebuffer),n.__webglDepthbuffer===void 0)n.__webglDepthbuffer=e.createRenderbuffer(),je(n.__webglDepthbuffer,t,!1);else{let r=t.stencilBuffer?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT,i=n.__webglDepthbuffer;e.bindRenderbuffer(e.RENDERBUFFER,i),e.framebufferRenderbuffer(e.FRAMEBUFFER,r,e.RENDERBUFFER,i)}d.bindFramebuffer(e.FRAMEBUFFER,null)}function Pe(t,n,r){let i=f.get(t);n!==void 0&&Ae(i.__webglFramebuffer,t,t.texture,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,0),r!==void 0&&Ne(t)}function Fe(t){let n=t.texture,r=f.get(t),i=f.get(n);t.addEventListener(`dispose`,ae),re(t);let a=t.textures,o=t.isWebGLCubeRenderTarget===!0,s=a.length>1;if(s||(i.__webglTexture===void 0&&(i.__webglTexture=e.createTexture()),i.__version=n.version,h.memory.textures++),o){r.__webglFramebuffer=[];for(let t=0;t<6;t++)if(n.mipmaps.length>0){r.__webglFramebuffer[t]=[];for(let i=0;i<n.mipmaps.length;i++)r.__webglFramebuffer[t][i]=e.createFramebuffer()}else r.__webglFramebuffer[t]=e.createFramebuffer()}else{if(n.mipmaps.length>0){r.__webglFramebuffer=[];for(let t=0;t<n.mipmaps.length;t++)r.__webglFramebuffer[t]=e.createFramebuffer()}else r.__webglFramebuffer=e.createFramebuffer();if(s)for(let t=0,n=a.length;t<n;t++){let n=f.get(a[t]);n.__webglTexture===void 0&&(n.__webglTexture=e.createTexture(),h.memory.textures++)}if(t.samples>0&&F(t)===!1){r.__webglMultisampledFramebuffer=e.createFramebuffer(),r.__webglColorRenderbuffer=[],d.bindFramebuffer(e.FRAMEBUFFER,r.__webglMultisampledFramebuffer);for(let n=0;n<a.length;n++){let i=a[n];r.__webglColorRenderbuffer[n]=e.createRenderbuffer(),e.bindRenderbuffer(e.RENDERBUFFER,r.__webglColorRenderbuffer[n]);let o=m.convert(i.format,i.colorSpace),s=m.convert(i.type),c=te(i.internalFormat,o,s,i.normalized,i.colorSpace,t.isXRRenderTarget===!0),l=Re(t);e.renderbufferStorageMultisample(e.RENDERBUFFER,l,c,t.width,t.height),e.framebufferRenderbuffer(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0+n,e.RENDERBUFFER,r.__webglColorRenderbuffer[n])}e.bindRenderbuffer(e.RENDERBUFFER,null),t.depthBuffer&&(r.__webglDepthRenderbuffer=e.createRenderbuffer(),je(r.__webglDepthRenderbuffer,t,!0)),d.bindFramebuffer(e.FRAMEBUFFER,null)}}if(o){d.bindTexture(e.TEXTURE_CUBE_MAP,i.__webglTexture),we(e.TEXTURE_CUBE_MAP,n);for(let i=0;i<6;i++)if(n.mipmaps.length>0)for(let a=0;a<n.mipmaps.length;a++)Ae(r.__webglFramebuffer[i][a],t,n,e.COLOR_ATTACHMENT0,e.TEXTURE_CUBE_MAP_POSITIVE_X+i,a);else Ae(r.__webglFramebuffer[i],t,n,e.COLOR_ATTACHMENT0,e.TEXTURE_CUBE_MAP_POSITIVE_X+i,0);k(n)?A(e.TEXTURE_CUBE_MAP):n.mipmaps.length>0&&e.texParameteri(e.TEXTURE_CUBE_MAP,e.TEXTURE_MAX_LEVEL,n.mipmaps.length-1),d.unbindTexture()}else if(s){for(let n=0,i=a.length;n<i;n++){let i=a[n],o=f.get(i),s=e.TEXTURE_2D;(t.isWebGL3DRenderTarget||t.isWebGLArrayRenderTarget)&&(s=t.isWebGL3DRenderTarget?e.TEXTURE_3D:e.TEXTURE_2D_ARRAY),d.bindTexture(s,o.__webglTexture),we(s,i),Ae(r.__webglFramebuffer,t,i,e.COLOR_ATTACHMENT0+n,s,0),k(i)&&A(s)}d.unbindTexture()}else{let a=e.TEXTURE_2D;if((t.isWebGL3DRenderTarget||t.isWebGLArrayRenderTarget)&&(a=t.isWebGL3DRenderTarget?e.TEXTURE_3D:e.TEXTURE_2D_ARRAY),d.bindTexture(a,i.__webglTexture),we(a,n),n.mipmaps.length>0)for(let i=0;i<n.mipmaps.length;i++)Ae(r.__webglFramebuffer[i],t,n,e.COLOR_ATTACHMENT0,a,i);else Ae(r.__webglFramebuffer,t,n,e.COLOR_ATTACHMENT0,a,0);k(n)?A(a):n.mipmaps.length>0&&e.texParameteri(a,e.TEXTURE_MAX_LEVEL,n.mipmaps.length-1),d.unbindTexture()}t.depthBuffer&&Ne(t)}function P(e){let t=e.textures;for(let n=0,r=t.length;n<r;n++){let r=t[n];if(k(r)&&r.mipmapsAutoUpdate===!0){let t=ee(e),n=f.get(r).__webglTexture;d.bindTexture(t,n),A(t),d.unbindTexture()}}}let Ie=[];function Le(t){if(t.samples>0){if(F(t)===!1){let n=t.textures,r=t.width,i=t.height,a=e.COLOR_BUFFER_BIT,o=t.stencilBuffer?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT,s=f.get(t),c=n.length>1;if(c)for(let t=0;t<n.length;t++)d.bindFramebuffer(e.FRAMEBUFFER,s.__webglMultisampledFramebuffer),e.framebufferRenderbuffer(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0+t,e.RENDERBUFFER,null),d.bindFramebuffer(e.FRAMEBUFFER,s.__webglFramebuffer),e.framebufferTexture2D(e.DRAW_FRAMEBUFFER,e.COLOR_ATTACHMENT0+t,e.TEXTURE_2D,null,0);d.bindFramebuffer(e.READ_FRAMEBUFFER,s.__webglMultisampledFramebuffer),t.texture.mipmaps.length>0?d.bindFramebuffer(e.DRAW_FRAMEBUFFER,s.__webglFramebuffer[0]):d.bindFramebuffer(e.DRAW_FRAMEBUFFER,s.__webglFramebuffer);for(let l=0;l<n.length;l++){if(t.resolveDepthBuffer&&(t.depthBuffer&&(a|=e.DEPTH_BUFFER_BIT),t.stencilBuffer&&t.resolveStencilBuffer&&(a|=e.STENCIL_BUFFER_BIT)),c){e.framebufferRenderbuffer(e.READ_FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.RENDERBUFFER,s.__webglColorRenderbuffer[l]);let t=f.get(n[l]).__webglTexture;e.framebufferTexture2D(e.DRAW_FRAMEBUFFER,e.COLOR_ATTACHMENT0,e.TEXTURE_2D,t,0)}e.blitFramebuffer(0,0,r,i,0,0,r,i,a,e.NEAREST),_===!0&&(Ie.length=0,Ie.push(e.COLOR_ATTACHMENT0+l),t.depthBuffer&&t.storeMultisampledDepthBuffer===!1&&Ie.push(o),e.invalidateFramebuffer(e.READ_FRAMEBUFFER,Ie))}if(d.bindFramebuffer(e.READ_FRAMEBUFFER,null),d.bindFramebuffer(e.DRAW_FRAMEBUFFER,null),c)for(let t=0;t<n.length;t++){d.bindFramebuffer(e.FRAMEBUFFER,s.__webglMultisampledFramebuffer),e.framebufferRenderbuffer(e.FRAMEBUFFER,e.COLOR_ATTACHMENT0+t,e.RENDERBUFFER,s.__webglColorRenderbuffer[t]);let r=f.get(n[t]).__webglTexture;d.bindFramebuffer(e.FRAMEBUFFER,s.__webglFramebuffer),e.framebufferTexture2D(e.DRAW_FRAMEBUFFER,e.COLOR_ATTACHMENT0+t,e.TEXTURE_2D,r,0)}d.bindFramebuffer(e.DRAW_FRAMEBUFFER,s.__webglMultisampledFramebuffer)}else if(t.depthBuffer&&t.storeMultisampledDepthBuffer===!1&&_){let n=t.stencilBuffer?e.DEPTH_STENCIL_ATTACHMENT:e.DEPTH_ATTACHMENT;e.invalidateFramebuffer(e.DRAW_FRAMEBUFFER,[n])}}}function Re(e){return Math.min(p.maxSamples,e.samples)}function F(e){let t=f.get(e);return e.samples>0&&u.has(`WEBGL_multisampled_render_to_texture`)===!0&&t.__useRenderToTexture!==!1}function ze(e){let t=h.render.frame;y.get(e)!==t&&(y.set(e,t),e.update())}function I(e,t){let n=e.colorSpace,r=e.format,i=e.type;return e.isCompressedTexture===!0||e.isVideoTexture===!0||n!==`srgb-linear`&&n!==``&&(Ht.getTransfer(n)===`srgb`?(r!==1023||i!==1009)&&L(`WebGLTextures: sRGB encoded textures have to use RGBAFormat and UnsignedByteType.`):R(`WebGLTextures: Unsupported texture color space:`,n)),t}function Be(e){return typeof HTMLImageElement<`u`&&e instanceof HTMLImageElement?(v.width=e.naturalWidth||e.width,v.height=e.naturalHeight||e.height):typeof VideoFrame<`u`&&e instanceof VideoFrame?(v.width=e.displayWidth,v.height=e.displayHeight):(v.width=e.width,v.height=e.height),v}this.allocateTextureUnit=he,this.resetTextureUnits=fe,this.getTextureUnits=pe,this.setTextureUnits=me,this.setTexture2D=_e,this.setTexture2DArray=ve,this.setTexture3D=ye,this.setTextureCube=be,this.rebindTextures=Pe,this.setupRenderTarget=Fe,this.updateRenderTargetMipmap=P,this.updateMultisampleRenderTarget=Le,this.setupDepthRenderbuffer=Ne,this.setupFrameBufferTexture=Ae,this.useMultisampledRTT=F,this.dispose=ce}function Ed(e,t){function n(n,r=``){let i,a=Ht.getTransfer(r);if(n===1009)return e.UNSIGNED_BYTE;if(n===1017)return e.UNSIGNED_SHORT_4_4_4_4;if(n===1018)return e.UNSIGNED_SHORT_5_5_5_1;if(n===35902)return e.UNSIGNED_INT_5_9_9_9_REV;if(n===35899)return e.UNSIGNED_INT_10F_11F_11F_REV;if(n===1010)return e.BYTE;if(n===1011)return e.SHORT;if(n===1012)return e.UNSIGNED_SHORT;if(n===1013)return e.INT;if(n===1014)return e.UNSIGNED_INT;if(n===1015)return e.FLOAT;if(n===1016)return e.HALF_FLOAT;if(n===1021)return e.ALPHA;if(n===1022)return e.RGB;if(n===1023)return e.RGBA;if(n===1026)return e.DEPTH_COMPONENT;if(n===1027)return e.DEPTH_STENCIL;if(n===1028)return e.RED;if(n===1029)return e.RED_INTEGER;if(n===1030)return e.RG;if(n===1031)return e.RG_INTEGER;if(n===1033)return e.RGBA_INTEGER;if(n===33776||n===33777||n===33778||n===33779){if(a===`srgb`){if(i=t.get(`WEBGL_compressed_texture_s3tc_srgb`),i!==null){if(n===33776)return i.COMPRESSED_SRGB_S3TC_DXT1_EXT;if(n===33777)return i.COMPRESSED_SRGB_ALPHA_S3TC_DXT1_EXT;if(n===33778)return i.COMPRESSED_SRGB_ALPHA_S3TC_DXT3_EXT;if(n===33779)return i.COMPRESSED_SRGB_ALPHA_S3TC_DXT5_EXT}else return null}else if(i=t.get(`WEBGL_compressed_texture_s3tc`),i!==null){if(n===33776)return i.COMPRESSED_RGB_S3TC_DXT1_EXT;if(n===33777)return i.COMPRESSED_RGBA_S3TC_DXT1_EXT;if(n===33778)return i.COMPRESSED_RGBA_S3TC_DXT3_EXT;if(n===33779)return i.COMPRESSED_RGBA_S3TC_DXT5_EXT}else return null}if(n===35840||n===35841||n===35842||n===35843){if(i=t.get(`WEBGL_compressed_texture_pvrtc`),i!==null){if(n===35840)return i.COMPRESSED_RGB_PVRTC_4BPPV1_IMG;if(n===35841)return i.COMPRESSED_RGB_PVRTC_2BPPV1_IMG;if(n===35842)return i.COMPRESSED_RGBA_PVRTC_4BPPV1_IMG;if(n===35843)return i.COMPRESSED_RGBA_PVRTC_2BPPV1_IMG}else return null}if(n===36196||n===37492||n===37496||n===37488||n===37489||n===37490||n===37491){if(i=t.get(`WEBGL_compressed_texture_etc`),i!==null){if(n===36196||n===37492)return a===`srgb`?i.COMPRESSED_SRGB8_ETC2:i.COMPRESSED_RGB8_ETC2;if(n===37496)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ETC2_EAC:i.COMPRESSED_RGBA8_ETC2_EAC;if(n===37488)return i.COMPRESSED_R11_EAC;if(n===37489)return i.COMPRESSED_SIGNED_R11_EAC;if(n===37490)return i.COMPRESSED_RG11_EAC;if(n===37491)return i.COMPRESSED_SIGNED_RG11_EAC}else return null}if(n===37808||n===37809||n===37810||n===37811||n===37812||n===37813||n===37814||n===37815||n===37816||n===37817||n===37818||n===37819||n===37820||n===37821){if(i=t.get(`WEBGL_compressed_texture_astc`),i!==null){if(n===37808)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR:i.COMPRESSED_RGBA_ASTC_4x4_KHR;if(n===37809)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_5x4_KHR:i.COMPRESSED_RGBA_ASTC_5x4_KHR;if(n===37810)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_5x5_KHR:i.COMPRESSED_RGBA_ASTC_5x5_KHR;if(n===37811)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_6x5_KHR:i.COMPRESSED_RGBA_ASTC_6x5_KHR;if(n===37812)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_6x6_KHR:i.COMPRESSED_RGBA_ASTC_6x6_KHR;if(n===37813)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_8x5_KHR:i.COMPRESSED_RGBA_ASTC_8x5_KHR;if(n===37814)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_8x6_KHR:i.COMPRESSED_RGBA_ASTC_8x6_KHR;if(n===37815)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_8x8_KHR:i.COMPRESSED_RGBA_ASTC_8x8_KHR;if(n===37816)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_10x5_KHR:i.COMPRESSED_RGBA_ASTC_10x5_KHR;if(n===37817)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_10x6_KHR:i.COMPRESSED_RGBA_ASTC_10x6_KHR;if(n===37818)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_10x8_KHR:i.COMPRESSED_RGBA_ASTC_10x8_KHR;if(n===37819)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_10x10_KHR:i.COMPRESSED_RGBA_ASTC_10x10_KHR;if(n===37820)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_12x10_KHR:i.COMPRESSED_RGBA_ASTC_12x10_KHR;if(n===37821)return a===`srgb`?i.COMPRESSED_SRGB8_ALPHA8_ASTC_12x12_KHR:i.COMPRESSED_RGBA_ASTC_12x12_KHR}else return null}if(n===36492||n===36494||n===36495){if(i=t.get(`EXT_texture_compression_bptc`),i!==null){if(n===36492)return a===`srgb`?i.COMPRESSED_SRGB_ALPHA_BPTC_UNORM_EXT:i.COMPRESSED_RGBA_BPTC_UNORM_EXT;if(n===36494)return i.COMPRESSED_RGB_BPTC_SIGNED_FLOAT_EXT;if(n===36495)return i.COMPRESSED_RGB_BPTC_UNSIGNED_FLOAT_EXT}else return null}if(n===36283||n===36284||n===36285||n===36286){if(i=t.get(`EXT_texture_compression_rgtc`),i!==null){if(n===36283)return i.COMPRESSED_RED_RGTC1_EXT;if(n===36284)return i.COMPRESSED_SIGNED_RED_RGTC1_EXT;if(n===36285)return i.COMPRESSED_RED_GREEN_RGTC2_EXT;if(n===36286)return i.COMPRESSED_SIGNED_RED_GREEN_RGTC2_EXT}else return null}return n===1020?e.UNSIGNED_INT_24_8:e[n]===void 0?null:e[n]}return{convert:n}}var Dd=`
void main() {

	gl_Position = vec4( position, 1.0 );

}`,Od=`
uniform sampler2DArray depthColor;
uniform float depthWidth;
uniform float depthHeight;

void main() {

	vec2 coord = vec2( gl_FragCoord.x / depthWidth, gl_FragCoord.y / depthHeight );

	if ( coord.x >= 1.0 ) {

		gl_FragDepth = texture( depthColor, vec3( coord.x - 1.0, coord.y, 1 ) ).r;

	} else {

		gl_FragDepth = texture( depthColor, vec3( coord.x, coord.y, 0 ) ).r;

	}

}`,kd=class{constructor(){this.texture=null,this.mesh=null,this.depthNear=0,this.depthFar=0}init(e,t){if(this.texture===null){let n=new ma(e.texture);(e.depthNear!==t.depthNear||e.depthFar!==t.depthFar)&&(this.depthNear=e.depthNear,this.depthFar=e.depthFar),this.texture=n}}getMesh(e){if(this.texture!==null&&this.mesh===null){let t=e.cameras[0].viewport,n=new Xo({vertexShader:Dd,fragmentShader:Od,uniforms:{depthColor:{value:this.texture},depthWidth:{value:t.z},depthHeight:{value:t.w}}});this.mesh=new q(new zo(20,20),n)}return this.mesh}reset(){this.texture=null,this.mesh=null}getDepthTexture(){return this.texture}},Ad=class extends ot{constructor(e,t){super();let n=this,r=null,i=1,a=null,o=`local-floor`,s=1,c=null,l=null,d=null,f=null,p=null,m=null,g=typeof XRWebGLBinding<`u`,_=new kd,v={},y=t.getContextAttributes(),x=null,S=null,C=[],w=[],O=new B,k=null,A=null,ee=new Qs;ee.viewport=new $t;let te=new Qs;te.viewport=new $t;let ne=[ee,te],j=new pc,re=null,M=null;this.cameraAutoUpdate=!0,this.enabled=!1,this.isPresenting=!1,this.getController=function(e){let t=C[e];return t===void 0&&(t=new Nn,C[e]=t),t.getTargetRaySpace()},this.getControllerGrip=function(e){let t=C[e];return t===void 0&&(t=new Nn,C[e]=t),t.getGripSpace()},this.getHand=function(e){let t=C[e];return t===void 0&&(t=new Nn,C[e]=t),t.getHandSpace()};function ie(e){let t=w.indexOf(e.inputSource);if(t===-1)return;let n=C[t];n!==void 0&&(n.update(e.inputSource,e.frame,c||a),n.dispatchEvent({type:e.type,data:e.inputSource}))}function ae(){r.removeEventListener(`select`,ie),r.removeEventListener(`selectstart`,ie),r.removeEventListener(`selectend`,ie),r.removeEventListener(`squeeze`,ie),r.removeEventListener(`squeezestart`,ie),r.removeEventListener(`squeezeend`,ie),r.removeEventListener(`end`,ae),r.removeEventListener(`inputsourceschange`,oe);for(let e=0;e<C.length;e++){let t=w[e];t!==null&&(w[e]=null,C[e].disconnect(t))}re=null,M=null,_.reset();for(let e in v)delete v[e];if(e.setRenderTarget(x),p=null,f=null,d=null,r=null,S=null,N.stop(),n.isPresenting=!1,e.setPixelRatio(k),e.setSize(O.width,O.height,!1),A!==null){let e=A.camera;e.fov=A.fov,e.zoom=A.zoom,e.updateProjectionMatrix(),A=null}n.dispatchEvent({type:`sessionend`})}this.setFramebufferScaleFactor=function(e){i=e,n.isPresenting===!0&&L(`WebXRManager: Cannot change framebuffer scale while presenting.`)},this.setReferenceSpaceType=function(e){o=e,n.isPresenting===!0&&L(`WebXRManager: Cannot change reference space type while presenting.`)},this.getReferenceSpace=function(){return c||a},this.setReferenceSpace=function(e){c=e},this.getBaseLayer=function(){return f===null?p:f},this.getBinding=function(){return d===null&&g&&(d=new XRWebGLBinding(r,t)),d},this.getFrame=function(){return m},this.getSession=function(){return r},this.setSession=async function(l){if(r=l,r!==null){if(x=e.getRenderTarget(),r.addEventListener(`select`,ie),r.addEventListener(`selectstart`,ie),r.addEventListener(`selectend`,ie),r.addEventListener(`squeeze`,ie),r.addEventListener(`squeezestart`,ie),r.addEventListener(`squeezeend`,ie),r.addEventListener(`end`,ae),r.addEventListener(`inputsourceschange`,oe),y.xrCompatible!==!0&&await t.makeXRCompatible(),k=e.getPixelRatio(),e.getSize(O),g&&`createProjectionLayer`in XRWebGLBinding.prototype){let n=null,a=null,o=null;y.depth&&(o=y.stencil?t.DEPTH24_STENCIL8:t.DEPTH_COMPONENT24,n=y.stencil?D:E,a=y.stencil?b:h);let s={colorFormat:t.RGBA8,depthFormat:o,scaleFactor:i};d=this.getBinding(),f=d.createProjectionLayer(s),r.updateRenderState({layers:[f]}),e.setPixelRatio(1),e.setSize(f.textureWidth,f.textureHeight,!1),S=new tn(f.textureWidth,f.textureHeight,{format:T,type:u,depthTexture:new fa(f.textureWidth,f.textureHeight,a,void 0,void 0,void 0,void 0,void 0,void 0,n),stencilBuffer:y.stencil,colorSpace:e.outputColorSpace,samples:y.antialias?4:0,resolveDepthBuffer:f.ignoreDepthValues===!1,resolveStencilBuffer:f.ignoreDepthValues===!1,storeMultisampledDepthBuffer:f.ignoreDepthValues===!1,storeMultisampledStencilBuffer:f.ignoreDepthValues===!1})}else{let n={antialias:y.antialias,alpha:!0,depth:y.depth,stencil:y.stencil,framebufferScaleFactor:i};p=new XRWebGLLayer(r,t,n),r.updateRenderState({baseLayer:p}),e.setPixelRatio(1),e.setSize(p.framebufferWidth,p.framebufferHeight,!1),S=new tn(p.framebufferWidth,p.framebufferHeight,{format:T,type:u,colorSpace:e.outputColorSpace,stencilBuffer:y.stencil,resolveDepthBuffer:p.ignoreDepthValues===!1,resolveStencilBuffer:p.ignoreDepthValues===!1,storeMultisampledDepthBuffer:p.ignoreDepthValues===!1,storeMultisampledStencilBuffer:p.ignoreDepthValues===!1})}S.isXRRenderTarget=!0,this.setFoveation(s),c=null,a=await r.requestReferenceSpace(o),N.setContext(r),N.start(),n.isPresenting=!0,n.dispatchEvent({type:`sessionstart`})}},this.getEnvironmentBlendMode=function(){if(r!==null)return r.environmentBlendMode},this.getDepthTexture=function(){return _.getDepthTexture()};function oe(e){for(let t=0;t<e.removed.length;t++){let n=e.removed[t],r=w.indexOf(n);r>=0&&(w[r]=null,C[r].disconnect(n))}for(let t=0;t<e.added.length;t++){let n=e.added[t],r=w.indexOf(n);if(r===-1){for(let e=0;e<C.length;e++)if(e>=w.length){w.push(n),r=e;break}else if(w[e]===null){w[e]=n,r=e;break}if(r===-1)break}let i=C[r];i&&i.connect(n)}}function se(e,t){t===null?e.matrixWorld.copy(e.matrix):e.matrixWorld.multiplyMatrices(t.matrixWorld,e.matrix),e.matrixWorldInverse.copy(e.matrixWorld).invert()}this.updateCamera=function(e){if(r===null)return;let t=e.near,n=e.far;_.texture!==null&&(_.depthNear>0&&(t=_.depthNear),_.depthFar>0&&(n=_.depthFar)),j.near=te.near=ee.near=t,j.far=te.far=ee.far=n,(re!==j.near||M!==j.far)&&(r.updateRenderState({depthNear:j.near,depthFar:j.far}),re=j.near,M=j.far),j.layers.mask=e.layers.mask|6,ee.layers.mask=j.layers.mask&-5,te.layers.mask=j.layers.mask&-3;let i=e.parent,a=j.cameras;se(j,i);for(let e=0;e<a.length;e++)se(a[e],i);j.projectionMatrix.copy(ee.projectionMatrix),j.projectionMatrixInverse.copy(ee.projectionMatrixInverse),A===null&&e.isPerspectiveCamera&&(A={camera:e,fov:e.fov,zoom:e.zoom}),ce(e,j,i)};function ce(e,t,n){n===null?e.matrix.copy(t.matrixWorld):(e.matrix.copy(n.matrixWorld),e.matrix.invert(),e.matrix.multiply(t.matrixWorld)),e.matrix.decompose(e.position,e.quaternion,e.scale),e.updateMatrixWorld(!0),e.projectionMatrix.copy(t.projectionMatrix),e.projectionMatrixInverse.copy(t.projectionMatrixInverse),e.isPerspectiveCamera&&(e.fov=ut*2*Math.atan(1/e.projectionMatrix.elements[5]),e.zoom=1)}this.getCamera=function(){return j},this.getFoveation=function(){if(f!==null||p!==null)return s},this.setFoveation=function(e){s=e,f!==null&&(f.fixedFoveation=e),p!==null&&p.fixedFoveation!==void 0&&(p.fixedFoveation=e)},this.hasDepthSensing=function(){return _.texture!==null},this.getDepthSensingMesh=function(){return _.getMesh(j)},this.getCameraTexture=function(e){return v[e]};let le=null;function ue(t,i){if(l=i.getViewerPose(c||a),m=i,l!==null){let t=l.views;p!==null&&(e.setRenderTargetFramebuffer(S,p.framebuffer),e.setRenderTarget(S));let i=!1;t.length!==j.cameras.length&&(j.cameras.length=0,i=!0);for(let n=0;n<t.length;n++){let r=t[n],a=null;if(p!==null)a=p.getViewport(r);else{let t=d.getViewSubImage(f,r);a=t.viewport,n===0&&(e.setRenderTargetTextures(S,t.colorTexture,t.depthStencilTexture),e.setRenderTarget(S))}let o=ne[n];o===void 0&&(o=new Qs,o.layers.enable(n),o.viewport=new $t,ne[n]=o),o.matrix.fromArray(r.transform.matrix),o.matrix.decompose(o.position,o.quaternion,o.scale),o.projectionMatrix.fromArray(r.projectionMatrix),o.projectionMatrixInverse.copy(o.projectionMatrix).invert(),o.viewport.set(a.x,a.y,a.width,a.height),n===0&&(j.matrix.copy(o.matrix),j.matrix.decompose(j.position,j.quaternion,j.scale)),i===!0&&j.cameras.push(o)}let a=r.enabledFeatures;if(a&&a.includes(`depth-sensing`)&&r.depthUsage==`gpu-optimized`&&g){d=n.getBinding();let e=d.getDepthInformation(t[0]);e&&e.isValid&&e.texture&&_.init(e,r.renderState)}if(a&&a.includes(`camera-access`)&&g){e.state.unbindTexture(),d=n.getBinding();for(let e=0;e<t.length;e++){let n=t[e].camera;if(n){let e=v[n];e||(e=new ma,v[n]=e);let t=d.getCameraImage(n);e.sourceTexture=t}}}}for(let e=0;e<C.length;e++){let t=w[e],n=C[e];t!==null&&n!==void 0&&n.update(t,i,c||a)}le&&le(t,i),i.detectedPlanes&&n.dispatchEvent({type:`planesdetected`,data:i}),m=null}let N=new Oc;N.setAnimationLoop(ue),this.setAnimationLoop=function(e){le=e},this.dispose=function(){}}},jd=new H,Md=new Lt;Md.set(-1,0,0,0,1,0,0,0,1);function Nd(e,t){function n(e,t){e.matrixAutoUpdate===!0&&e.updateMatrix(),t.value.copy(e.matrix)}function r(t,n){n.color.getRGB(t.fogColor.value,Ko(e)),n.isFog?(t.fogNear.value=n.near,t.fogFar.value=n.far):n.isFogExp2&&(t.fogDensity.value=n.density)}function i(e,t,n,r,i){t.isNodeMaterial?t.uniformsNeedUpdate=!1:t.isMeshBasicMaterial?a(e,t):t.isMeshLambertMaterial?(a(e,t),t.envMap&&(e.envMapIntensity.value=t.envMapIntensity)):t.isMeshToonMaterial?(a(e,t),d(e,t)):t.isMeshPhongMaterial?(a(e,t),u(e,t),t.envMap&&(e.envMapIntensity.value=t.envMapIntensity)):t.isMeshStandardMaterial?(a(e,t),f(e,t),t.isMeshPhysicalMaterial&&p(e,t,i)):t.isMeshMatcapMaterial?(a(e,t),m(e,t)):t.isMeshDepthMaterial?a(e,t):t.isMeshDistanceMaterial?(a(e,t),h(e,t)):t.isMeshNormalMaterial?a(e,t):t.isLineBasicMaterial?(o(e,t),t.isLineDashedMaterial&&s(e,t)):t.isPointsMaterial?c(e,t,n,r):t.isSpriteMaterial?l(e,t):t.isShadowMaterial?(e.color.value.copy(t.color),e.opacity.value=t.opacity):t.isShaderMaterial&&(t.uniformsNeedUpdate=!1)}function a(e,r){e.opacity.value=r.opacity,r.color&&e.diffuse.value.copy(r.color),r.emissive&&e.emissive.value.copy(r.emissive).multiplyScalar(r.emissiveIntensity),r.map&&(e.map.value=r.map,n(r.map,e.mapTransform)),r.alphaMap&&(e.alphaMap.value=r.alphaMap,n(r.alphaMap,e.alphaMapTransform)),r.bumpMap&&(e.bumpMap.value=r.bumpMap,n(r.bumpMap,e.bumpMapTransform),e.bumpScale.value=r.bumpScale,r.side===1&&(e.bumpScale.value*=-1)),r.normalMap&&(e.normalMap.value=r.normalMap,n(r.normalMap,e.normalMapTransform),e.normalScale.value.copy(r.normalScale),r.side===1&&e.normalScale.value.negate()),r.displacementMap&&(e.displacementMap.value=r.displacementMap,n(r.displacementMap,e.displacementMapTransform),e.displacementScale.value=r.displacementScale,e.displacementBias.value=r.displacementBias),r.emissiveMap&&(e.emissiveMap.value=r.emissiveMap,n(r.emissiveMap,e.emissiveMapTransform)),r.specularMap&&(e.specularMap.value=r.specularMap,n(r.specularMap,e.specularMapTransform)),r.alphaTest>0&&(e.alphaTest.value=r.alphaTest);let i=t.get(r),a=i.envMap,o=i.envMapRotation;a&&(e.envMap.value=a,e.envMapRotation.value.setFromMatrix4(jd.makeRotationFromEuler(o)).transpose(),a.isCubeTexture&&a.isRenderTargetTexture===!1&&e.envMapRotation.value.premultiply(Md),e.reflectivity.value=r.reflectivity,e.ior.value=r.ior,e.refractionRatio.value=r.refractionRatio),r.lightMap&&(e.lightMap.value=r.lightMap,e.lightMapIntensity.value=r.lightMapIntensity,n(r.lightMap,e.lightMapTransform)),r.aoMap&&(e.aoMap.value=r.aoMap,e.aoMapIntensity.value=r.aoMapIntensity,n(r.aoMap,e.aoMapTransform))}function o(e,t){e.diffuse.value.copy(t.color),e.opacity.value=t.opacity,t.map&&(e.map.value=t.map,n(t.map,e.mapTransform))}function s(e,t){e.dashSize.value=t.dashSize,e.totalSize.value=t.dashSize+t.gapSize,e.scale.value=t.scale}function c(e,t,r,i){e.diffuse.value.copy(t.color),e.opacity.value=t.opacity,e.size.value=t.size*r,e.scale.value=i*.5,t.map&&(e.map.value=t.map,n(t.map,e.uvTransform)),t.alphaMap&&(e.alphaMap.value=t.alphaMap,n(t.alphaMap,e.alphaMapTransform)),t.alphaTest>0&&(e.alphaTest.value=t.alphaTest)}function l(e,t){e.diffuse.value.copy(t.color),e.opacity.value=t.opacity,e.rotation.value=t.rotation,t.map&&(e.map.value=t.map,n(t.map,e.mapTransform)),t.alphaMap&&(e.alphaMap.value=t.alphaMap,n(t.alphaMap,e.alphaMapTransform)),t.alphaTest>0&&(e.alphaTest.value=t.alphaTest)}function u(e,t){e.specular.value.copy(t.specular),e.shininess.value=Math.max(t.shininess,1e-4)}function d(e,t){t.gradientMap&&(e.gradientMap.value=t.gradientMap)}function f(e,t){e.metalness.value=t.metalness,t.metalnessMap&&(e.metalnessMap.value=t.metalnessMap,n(t.metalnessMap,e.metalnessMapTransform)),e.roughness.value=t.roughness,t.roughnessMap&&(e.roughnessMap.value=t.roughnessMap,n(t.roughnessMap,e.roughnessMapTransform)),t.envMap&&(e.envMapIntensity.value=t.envMapIntensity)}function p(e,t,r){e.ior.value=t.ior,t.diffuseRoughness>0&&(e.diffuseRoughness.value=t.diffuseRoughness,t.diffuseRoughnessMap&&(e.diffuseRoughnessMap.value=t.diffuseRoughnessMap,n(t.diffuseRoughnessMap,e.diffuseRoughnessMapTransform))),t.sheen>0&&(e.sheenColor.value.copy(t.sheenColor).multiplyScalar(t.sheen),e.sheenRoughness.value=t.sheenRoughness,t.sheenColorMap&&(e.sheenColorMap.value=t.sheenColorMap,n(t.sheenColorMap,e.sheenColorMapTransform)),t.sheenRoughnessMap&&(e.sheenRoughnessMap.value=t.sheenRoughnessMap,n(t.sheenRoughnessMap,e.sheenRoughnessMapTransform))),t.clearcoat>0&&(e.clearcoat.value=t.clearcoat,e.clearcoatRoughness.value=t.clearcoatRoughness,t.clearcoatMap&&(e.clearcoatMap.value=t.clearcoatMap,n(t.clearcoatMap,e.clearcoatMapTransform)),t.clearcoatRoughnessMap&&(e.clearcoatRoughnessMap.value=t.clearcoatRoughnessMap,n(t.clearcoatRoughnessMap,e.clearcoatRoughnessMapTransform)),t.clearcoatNormalMap&&(e.clearcoatNormalMap.value=t.clearcoatNormalMap,n(t.clearcoatNormalMap,e.clearcoatNormalMapTransform),e.clearcoatNormalScale.value.copy(t.clearcoatNormalScale),t.side===1&&e.clearcoatNormalScale.value.negate())),t.dispersion>0&&(e.dispersion.value=t.dispersion),t.retroreflectivity>0&&(e.retroreflectivity.value=t.retroreflectivity),t.iridescence>0&&(e.iridescence.value=t.iridescence,e.iridescenceIOR.value=t.iridescenceIOR,e.iridescenceThicknessMinimum.value=t.iridescenceThicknessMinimum,e.iridescenceThicknessMaximum.value=t.iridescenceThicknessMaximum,t.iridescenceMap&&(e.iridescenceMap.value=t.iridescenceMap,n(t.iridescenceMap,e.iridescenceMapTransform)),t.iridescenceThicknessMap&&(e.iridescenceThicknessMap.value=t.iridescenceThicknessMap,n(t.iridescenceThicknessMap,e.iridescenceThicknessMapTransform))),t.transmission>0&&(e.transmission.value=t.transmission,e.transmissionSamplerMap.value=r.texture,e.transmissionSamplerSize.value.set(r.width,r.height),t.transmissionMap&&(e.transmissionMap.value=t.transmissionMap,n(t.transmissionMap,e.transmissionMapTransform)),e.thickness.value=t.thickness,t.thicknessMap&&(e.thicknessMap.value=t.thicknessMap,n(t.thicknessMap,e.thicknessMapTransform)),e.attenuationDistance.value=t.attenuationDistance,e.attenuationColor.value.copy(t.attenuationColor)),t.anisotropy>0&&(e.anisotropyVector.value.set(t.anisotropy*Math.cos(t.anisotropyRotation),t.anisotropy*Math.sin(t.anisotropyRotation)),t.anisotropyMap&&(e.anisotropyMap.value=t.anisotropyMap,n(t.anisotropyMap,e.anisotropyMapTransform))),e.specularIntensity.value=t.specularIntensity,e.specularColor.value.copy(t.specularColor),t.specularColorMap&&(e.specularColorMap.value=t.specularColorMap,n(t.specularColorMap,e.specularColorMapTransform)),t.specularIntensityMap&&(e.specularIntensityMap.value=t.specularIntensityMap,n(t.specularIntensityMap,e.specularIntensityMapTransform))}function m(e,t){t.matcap&&(e.matcap.value=t.matcap)}function h(e,n){let r=t.get(n).light;e.referencePosition.value.setFromMatrixPosition(r.matrixWorld),e.nearDistance.value=r.shadow.camera.near,e.farDistance.value=r.shadow.camera.far}return{refreshFogUniforms:r,refreshMaterialUniforms:i}}function Pd(e,t,n,r){let i={},a={};function o(e,t){let n=t.program;r.uniformBlockBinding(e,n,i[e.id])}function s(e,n){let o=i[e.id];o===void 0&&(m(e),o=c(e),i[e.id]=o,e.addEventListener(`dispose`,g));let s=n.program;r.updateUBOMapping(e,s);let u=t.render.frame;a[e.id]!==u&&(l(e),a[e.id]=u)}function c(t){let n=e.createBuffer(),r=t.__size,i=t.usage;return e.bindBuffer(e.UNIFORM_BUFFER,n),e.bufferData(e.UNIFORM_BUFFER,r,i),e.bindBuffer(e.UNIFORM_BUFFER,null),n}function l(t){let n=i[t.id],r=t.uniforms,a=t.__cache;e.bindBuffer(e.UNIFORM_BUFFER,n);for(let e=0,t=r.length;e<t;e++){let t=r[e];if(Array.isArray(t))for(let n=0,r=t.length;n<r;n++)u(t[n],e,n,a);else u(t,e,0,a)}e.bindBuffer(e.UNIFORM_BUFFER,null)}function u(t,n,r,i){if(f(t,n,r,i)===!0){let n=t.__offset,r=t.value;if(Array.isArray(r)){let e=0;for(let n=0;n<r.length;n++){let i=r[n],a=h(i,!0);d(i,t.__data,e),e+=a.storage/Float32Array.BYTES_PER_ELEMENT}}else d(r,t.__data,0);e.bufferSubData(e.UNIFORM_BUFFER,n,t.__data)}}function d(e,t,n){typeof e==`number`||typeof e==`boolean`?t[n]=e:e.isMatrix3?(t[n]=e.elements[0],t[n+1]=e.elements[1],t[n+2]=e.elements[2],t[n+3]=0,t[n+4]=e.elements[3],t[n+5]=e.elements[4],t[n+6]=e.elements[5],t[n+7]=0,t[n+8]=e.elements[6],t[n+9]=e.elements[7],t[n+10]=e.elements[8],t[n+11]=0):ArrayBuffer.isView(e)?t.set(e.subarray(0,t.length-n),n):e.toArray(t,n)}function f(e,t,n,r){let i=e.value,a=t+`_`+n;if(Array.isArray(i)){r[a]===void 0&&(r[a]=[]);let e=r[a],t=!1;for(let n=0;n<i.length;n++)p(i[n],e,n)===!0&&(t=!0);return t}return p(i,r,a)}function p(e,t,n){if(t[n]===void 0)return t[n]=typeof e==`number`||typeof e==`boolean`?e:ArrayBuffer.isView(e)?e.slice():e.clone(),!0;{let r=t[n];if(typeof e==`number`||typeof e==`boolean`){if(r!==e)return t[n]=e,!0}else if(ArrayBuffer.isView(e))return!0;else if(r.equals(e)===!1)return r.copy(e),!0}return!1}function m(e){let t=e.uniforms,n=0;for(let e=0,r=t.length;e<r;e++){let r=Array.isArray(t[e])?t[e]:[t[e]];for(let i=0,a=r.length;i<a;i++){let a=r[i],o=Array.isArray(a.value)?a.value:[a.value],s=Array.isArray(t[e])||Array.isArray(a.value),c=n;for(let e=0,t=o.length;e<t;e++){let t=o[e],r=h(t,s),i=n%16,a=i%r.boundary,l=i+a;n+=a,l!==0&&16-l<r.storage&&(n+=16-l),e===0&&(c=n),n+=r.storage}a.__data=new(a.type===`int`?Int32Array:a.type===`uint`?Uint32Array:Float32Array)((n-c)/Float32Array.BYTES_PER_ELEMENT),a.__offset=c}}let r=n%16;return r>0&&(n+=16-r),e.__size=n,e.__cache={},this}function h(e,t){let n={boundary:0,storage:0};return typeof e==`number`||typeof e==`boolean`?(n.boundary=4,n.storage=4):e.isVector2?(n.boundary=8,n.storage=8):e.isVector3||e.isColor?(n.boundary=16,n.storage=12):e.isVector4?(n.boundary=16,n.storage=16):e.isMatrix3?(n.boundary=16,n.storage=48):e.isMatrix4?(n.boundary=16,n.storage=64):e.isTexture?L(`WebGLRenderer: Texture samplers can not be part of an uniforms group.`):ArrayBuffer.isView(e)?(n.boundary=16,n.storage=e.byteLength):L(`WebGLRenderer: Unsupported uniform value type.`,e),t===!0&&(n.boundary=16,n.storage=Math.ceil(n.storage/16)*16),n}function g(t){let n=t.target;n.removeEventListener(`dispose`,g),e.deleteBuffer(i[n.id]),delete i[n.id],delete a[n.id]}function _(){for(let t in i)e.deleteBuffer(i[t]);i={},a={}}return{bind:o,update:s,dispose:_}}var Fd=new Uint16Array([12469,15057,12620,14925,13266,14620,13807,14376,14323,13990,14545,13625,14713,13328,14840,12882,14931,12528,14996,12233,15039,11829,15066,11525,15080,11295,15085,10976,15082,10705,15073,10495,13880,14564,13898,14542,13977,14430,14158,14124,14393,13732,14556,13410,14702,12996,14814,12596,14891,12291,14937,11834,14957,11489,14958,11194,14943,10803,14921,10506,14893,10278,14858,9960,14484,14039,14487,14025,14499,13941,14524,13740,14574,13468,14654,13106,14743,12678,14818,12344,14867,11893,14889,11509,14893,11180,14881,10751,14852,10428,14812,10128,14765,9754,14712,9466,14764,13480,14764,13475,14766,13440,14766,13347,14769,13070,14786,12713,14816,12387,14844,11957,14860,11549,14868,11215,14855,10751,14825,10403,14782,10044,14729,9651,14666,9352,14599,9029,14967,12835,14966,12831,14963,12804,14954,12723,14936,12564,14917,12347,14900,11958,14886,11569,14878,11247,14859,10765,14828,10401,14784,10011,14727,9600,14660,9289,14586,8893,14508,8533,15111,12234,15110,12234,15104,12216,15092,12156,15067,12010,15028,11776,14981,11500,14942,11205,14902,10752,14861,10393,14812,9991,14752,9570,14682,9252,14603,8808,14519,8445,14431,8145,15209,11449,15208,11451,15202,11451,15190,11438,15163,11384,15117,11274,15055,10979,14994,10648,14932,10343,14871,9936,14803,9532,14729,9218,14645,8742,14556,8381,14461,8020,14365,7603,15273,10603,15272,10607,15267,10619,15256,10631,15231,10614,15182,10535,15118,10389,15042,10167,14963,9787,14883,9447,14800,9115,14710,8665,14615,8318,14514,7911,14411,7507,14279,7198,15314,9675,15313,9683,15309,9712,15298,9759,15277,9797,15229,9773,15166,9668,15084,9487,14995,9274,14898,8910,14800,8539,14697,8234,14590,7790,14479,7409,14367,7067,14178,6621,15337,8619,15337,8631,15333,8677,15325,8769,15305,8871,15264,8940,15202,8909,15119,8775,15022,8565,14916,8328,14804,8009,14688,7614,14569,7287,14448,6888,14321,6483,14088,6171,15350,7402,15350,7419,15347,7480,15340,7613,15322,7804,15287,7973,15229,8057,15148,8012,15046,7846,14933,7611,14810,7357,14682,7069,14552,6656,14421,6316,14251,5948,14007,5528,15356,5942,15356,5977,15353,6119,15348,6294,15332,6551,15302,6824,15249,7044,15171,7122,15070,7050,14949,6861,14818,6611,14679,6349,14538,6067,14398,5651,14189,5311,13935,4958,15359,4123,15359,4153,15356,4296,15353,4646,15338,5160,15311,5508,15263,5829,15188,6042,15088,6094,14966,6001,14826,5796,14678,5543,14527,5287,14377,4985,14133,4586,13869,4257,15360,1563,15360,1642,15358,2076,15354,2636,15341,3350,15317,4019,15273,4429,15203,4732,15105,4911,14981,4932,14836,4818,14679,4621,14517,4386,14359,4156,14083,3795,13808,3437,15360,122,15360,137,15358,285,15355,636,15344,1274,15322,2177,15281,2765,15215,3223,15120,3451,14995,3569,14846,3567,14681,3466,14511,3305,14344,3121,14037,2800,13753,2467,15360,0,15360,1,15359,21,15355,89,15346,253,15325,479,15287,796,15225,1148,15133,1492,15008,1749,14856,1882,14685,1886,14506,1783,14324,1608,13996,1398,13702,1183]),Id=null;function Ld(){return Id===null&&(Id=new wi(Fd,16,16,A,_),Id.name=`DFG_LUT`,Id.minFilter=s,Id.magFilter=s,Id.wrapS=n,Id.wrapT=n,Id.generateMipmaps=!1,Id.needsUpdate=!0),Id}var Rd=class{constructor(e={}){let{canvas:t=$e(),context:n=null,depth:r=!0,stencil:i=!1,alpha:a=!1,antialias:o=!1,premultipliedAlpha:s=!0,preserveDrawingBuffer:c=!1,powerPreference:d=`default`,failIfMajorPerformanceCaveat:f=!1,reversedDepthBuffer:m=!1,outputBufferType:g=u}=e;this.isWebGLRenderer=!0;let x;if(n!==null){if(typeof WebGLRenderingContext<`u`&&n instanceof WebGLRenderingContext)throw Error(`THREE.WebGLRenderer: WebGL 1 is not supported since r163.`);x=n.getContextAttributes().alpha}else x=a;let S=g,C=new Set([te,ee,k]),w=new Set([u,h,p,b,v,y]),T=new Uint32Array(4),E=new Int32Array(4),D={textures:[],min:[],max:[],resolution:[]},O=null,A=null,ne=[],j=[],re=null;this.domElement=t,this.debug={checkShaderErrors:!0,diagnostics:{keywords:!1},onShaderError:null},this.autoClear=!0,this.autoClearColor=!0,this.autoClearDepth=!0,this.autoClearStencil=!0,this.sortObjects=!0,this.clippingPlanes=[],this.localClippingEnabled=!1,this.toneMapping=0,this.toneMappingExposure=1,this.transmissionResolutionScale=1;let M=this,ie=!1,ae=null,oe=null,se=null,ce=null;this._outputColorSpace=He;let le=0,ue=0,N=null,de=-1,fe=null,pe=new $t,me=new $t,he=null,ge=new W(0),_e=0,ve=t.width,ye=t.height,be=1,xe=null,Se=null,Ce=new $t(0,0,ve,ye),we=new $t(0,0,ve,ye),Te=!1,Ee=new Bi,De=new Hi,Oe=!1,ke=!1,Ae=new H,je=new V,Me=new $t,Ne={background:null,fog:null,environment:null,overrideMaterial:null,isScene:!0},Pe=!1;function Fe(){return N===null?be:1}let P=n;function Ie(e,n){return t.getContext(e,n)}let Le,Re,F,ze,I,Be,Ve,Ue,We,Ge,Ke,qe,Je,Xe,Ze,Qe,et,nt,rt,at,ot,st,ct;try{let e={alpha:!0,depth:r,stencil:i,antialias:o,premultipliedAlpha:s,preserveDrawingBuffer:c,powerPreference:d,failIfMajorPerformanceCaveat:f};if(`setAttribute`in t&&t.setAttribute(`data-engine`,`three.js r187`),t.addEventListener(`webglcontextlost`,dt,!1),t.addEventListener(`webglcontextrestored`,z,!1),t.addEventListener(`webglcontextcreationerror`,ft,!1),P===null){let t=`webgl2`;if(P=Ie(t,e),P===null)throw Ie(t)?Error(`THREE.WebGLRenderer: Error creating WebGL context with your selected attributes.`):Error(`THREE.WebGLRenderer: Error creating WebGL context.`)}lt()}catch(e){throw t.removeEventListener(`webglcontextlost`,dt,!1),t.removeEventListener(`webglcontextrestored`,z,!1),t.removeEventListener(`webglcontextcreationerror`,ft,!1),R(`WebGLRenderer: `+e.message),e}function lt(){Le=new il(P),Le.init(),ot=new Ed(P,Le),Re=new Rc(P,Le,e,ot),F=new wd(P,Le),Re.reversedDepthBuffer&&m&&F.buffers.depth.setReversed(!0),oe=P.createFramebuffer(),se=P.createFramebuffer(),ce=P.createFramebuffer(),ze=new sl(P),I=new id,Be=new Td(P,Le,F,I,Re,ot,ze),Ve=new rl(M),Ue=new kc(P),st=new Ic(P,Ue),We=new al(P,Ue,ze,st),Ge=new ll(P,We,Ue,st,ze),nt=new cl(P,Re,Be),Ze=new zc(I),Ke=new rd(M,Ve,Le,Re,st,Ze),qe=new Nd(M,I),Je=new cd,Xe=new hd(Le),et=new Fc(M,Ve,F,Ge,x,s),Qe=new Cd(M,Ge,Re),ct=new Pd(P,ze,Re,F),rt=new Lc(P,Le,ze),at=new ol(P,Le,ze),ze.programs=Ke.programs,M.capabilities=Re,M.extensions=Le,M.properties=I,M.renderLists=Je,M.shadowMap=Qe,M.state=F,M.info=ze}S!==1009&&(re=new dl(S,t.width,t.height,o,r,i));let ut=new Ad(M,P);this.xr=ut,this.getContext=function(){return P},this.getContextAttributes=function(){return P.getContextAttributes()},this.forceContextLoss=function(){let e=Le.get(`WEBGL_lose_context`);e&&e.loseContext()},this.forceContextRestore=function(){let e=Le.get(`WEBGL_lose_context`);e&&e.restoreContext()},this.getPixelRatio=function(){return be},this.setPixelRatio=function(e){e!==void 0&&(be=e,this.setSize(ve,ye,!1))},this.getSize=function(e){return e.set(ve,ye)},this.setSize=function(e,n,r=!0){ut.isPresenting?L(`WebGLRenderer: Can't change size while VR device is presenting.`):(ve=e,ye=n,t.width=Math.floor(e*be),t.height=Math.floor(n*be),r===!0&&(t.style.width=e+`px`,t.style.height=n+`px`),re!==null&&re.setSize(t.width,t.height),this.setViewport(0,0,e,n))},this.getDrawingBufferSize=function(e){return e.set(ve*be,ye*be).floor()},this.setDrawingBufferSize=function(e,n,r){ve=e,ye=n,be=r,t.width=Math.floor(e*r),t.height=Math.floor(n*r),this.setViewport(0,0,e,n)},this.setEffects=function(e){if(S===1009)R(`WebGLRenderer: setEffects() requires outputBufferType set to HalfFloatType or FloatType.`);else{if(e){for(let t=0;t<e.length;t++)if(e[t].isOutputPass===!0){L(`WebGLRenderer: OutputPass is not needed in setEffects(). Tone mapping and color space conversion are applied automatically.`);break}}re.setEffects(e||[])}},this.getCurrentViewport=function(e){return e.copy(pe)},this.getViewport=function(e){return e.copy(Ce)},this.setViewport=function(e,t,n,r){e.isVector4?Ce.set(e.x,e.y,e.z,e.w):Ce.set(e,t,n,r),F.viewport(pe.copy(Ce).multiplyScalar(Fe()).round())},this.getScissor=function(e){return e.copy(we)},this.setScissor=function(e,t,n,r){e.isVector4?we.set(e.x,e.y,e.z,e.w):we.set(e,t,n,r),F.scissor(me.copy(we).multiplyScalar(Fe()).round())},this.getScissorTest=function(){return Te},this.setScissorTest=function(e){F.setScissorTest(Te=e)},this.setOpaqueSort=function(e){xe=e},this.setTransparentSort=function(e){Se=e},this.getClearColor=function(e){return e.copy(et.getClearColor())},this.setClearColor=function(){et.setClearColor(...arguments)},this.getClearAlpha=function(){return et.getClearAlpha()},this.setClearAlpha=function(){et.setClearAlpha(...arguments)},this.clear=function(e=!0,t=!0,n=!0){let r=0;if(e){let e=!1;if(N!==null){let t=N.texture.format;e=C.has(t)}if(e){let e=N.texture.type,t=w.has(e),n=et.getClearColor(),r=et.getClearAlpha(),i=n.r,a=n.g,o=n.b;t?(T[0]=i,T[1]=a,T[2]=o,T[3]=r,P.clearBufferuiv(P.COLOR,0,T)):(E[0]=i,E[1]=a,E[2]=o,E[3]=r,P.clearBufferiv(P.COLOR,0,E))}else r|=P.COLOR_BUFFER_BIT}t&&(r|=P.DEPTH_BUFFER_BIT,this.state.buffers.depth.setMask(!0)),n&&(r|=P.STENCIL_BUFFER_BIT,this.state.buffers.stencil.setMask(4294967295)),r!==0&&P.clear(r)},this.clearColor=function(){this.clear(!0,!1,!1)},this.clearDepth=function(){this.clear(!1,!0,!1)},this.clearStencil=function(){this.clear(!1,!1,!0)},this.setNodesHandler=function(e){e.setRenderer(this),ae=e},this.dispose=function(){t.removeEventListener(`webglcontextlost`,dt,!1),t.removeEventListener(`webglcontextrestored`,z,!1),t.removeEventListener(`webglcontextcreationerror`,ft,!1),et.dispose(),Je.dispose(),Xe.dispose(),Be.dispose(),I.dispose(),Ve.dispose(),Ge.dispose(),We.dispose(),st.dispose(),ct.dispose(),Ke.dispose(),ut.dispose(),ut.removeEventListener(`sessionstart`,yt),ut.removeEventListener(`sessionend`,bt),xt.stop()};function dt(e){e.preventDefault(),tt(`WebGLRenderer: Context Lost.`),ie=!0}function z(){tt(`WebGLRenderer: Context Restored.`),ie=!1;let e=ze.autoReset,t=Qe.enabled,n=Qe.autoUpdate,r=Qe.needsUpdate,i=Qe.type;lt(),ze.autoReset=e,Qe.enabled=t,Qe.autoUpdate=n,Qe.needsUpdate=r,Qe.type=i}function ft(e){R(`WebGLRenderer: A WebGL context could not be created. Reason: `,e.statusMessage)}function pt(e){let t=e.target;t.removeEventListener(`dispose`,pt),mt(t)}function mt(e){ht(e),I.remove(e)}function ht(e){let t=I.get(e).programs;t!==void 0&&(t.forEach(function(e){Ke.releaseProgram(e)}),e.isShaderMaterial&&Ke.releaseShaderCache(e))}this.renderBufferDirect=function(e,t,n,r,i,a){t===null&&(t=Ne);let o=i.isMesh&&i.matrixWorld.determinantAffine()<0,s=Mt(e,t,n,r,i);F.setMaterial(r,o);let c=n.index,l=1;if(r.wireframe===!0){if(c=We.getWireframeAttribute(n),c===void 0)return;l=2}let u=n.drawRange,d=n.attributes.position,f=u.start*l,p=(u.start+u.count)*l;a!==null&&(f=Math.max(f,a.start*l),p=Math.min(p,(a.start+a.count)*l)),c===null?d!=null&&(f=Math.max(f,0),p=Math.min(p,d.count)):(f=Math.max(f,0),p=Math.min(p,c.count));let m=p-f;if(m<0||m===1/0)return;st.setup(i,r,s,n,c);let h,g=rt;if(c!==null&&(h=Ue.get(c),g=at,g.setIndex(h)),i.isMesh)r.wireframe===!0?(F.setLineWidth(r.wireframeLinewidth*Fe()),g.setMode(P.LINES)):g.setMode(P.TRIANGLES);else if(i.isLine){let e=r.linewidth;e===void 0&&(e=1),F.setLineWidth(e*Fe()),i.isLineSegments?g.setMode(P.LINES):i.isLineLoop?g.setMode(P.LINE_LOOP):g.setMode(P.LINE_STRIP)}else i.isPoints?g.setMode(P.POINTS):i.isSprite&&g.setMode(P.TRIANGLES);if(i.isBatchedMesh){if(Le.get(`WEBGL_multi_draw`))g.renderMultiDraw(i._multiDrawStarts,i._multiDrawCounts,i._multiDrawCount);else{let e=i._multiDrawStarts,t=i._multiDrawCounts,n=i._multiDrawCount,a=c?Ue.get(c).bytesPerElement:1,o=I.get(r).currentProgram.getUniforms();for(let r=0;r<n;r++)o.setValue(P,`_gl_DrawID`,r),g.render(e[r]/a,t[r])}}else if(i.isInstancedMesh)g.renderInstances(f,m,i.count);else if(n.isInstancedBufferGeometry){let e=n._maxInstanceCount===void 0?1/0:n._maxInstanceCount,t=Math.min(n.instanceCount,e);g.renderInstances(f,m,t)}else g.render(f,m)};function gt(e,t,n,r){ae!==null&&e.isNodeMaterial&&ae.setObject(r,e),Oe===!0&&Ze.setState(e,n,!1),e.transparent===!0&&e.side===2&&e.forceSinglePass===!1?(e.side=1,e.needsUpdate=!0,Ot(e,t,r),e.side=0,e.needsUpdate=!0,Ot(e,t,r),e.side=2):Ot(e,t,r)}this.compile=function(e,t,n=null){n===null&&(n=e),ae!==null&&ae.renderStart(e,t,n),A=Xe.get(n),A.init(t),j.push(A),n.traverseVisible(function(e){e.isLight&&e.layers.test(t.layers)&&(A.pushLight(e),e.castShadow&&A.pushShadow(e))}),e!==n&&e.traverseVisible(function(e){e.isLight&&e.layers.test(t.layers)&&(A.pushLight(e),e.castShadow&&A.pushShadow(e))}),A.setupLights(),ae!==null&&ae.updateLights(A.state.lightsArray),ke=this.localClippingEnabled,Oe=Ze.init(this.clippingPlanes,ke),Oe===!0&&Ze.setGlobalState(this.clippingPlanes,t),ae!==null&&Qe.render(A.state.shadowsArray,n,t);let r=new Set;return e.traverse(function(e){if(!(e.isMesh||e.isPoints||e.isLine||e.isSprite))return;let i=e.material;if(i){if(Array.isArray(i))for(let a=0;a<i.length;a++){let o=i[a];gt(o,n,t,e),r.add(o)}else gt(i,n,t,e),r.add(i)}}),A=j.pop(),ae!==null&&ae.renderEnd(),r},this.compileAsync=function(e,t,n=null){let r=this.compile(e,t,n);return new Promise(t=>{function n(){r.forEach(function(e){let t=I.get(e).currentProgram;(t===void 0||t.isReady())&&r.delete(e)}),r.size===0?t(e):setTimeout(n,10)}Le.get(`KHR_parallel_shader_compile`)===null?setTimeout(n,10):n()})};let _t=null;function vt(e){_t&&_t(e)}function yt(){xt.stop()}function bt(){xt.start()}let xt=new Oc;xt.setAnimationLoop(vt),typeof self<`u`&&xt.setContext(self),this.setAnimationLoop=function(e){_t=e,ut.setAnimationLoop(e),e===null?xt.stop():xt.start()},ut.addEventListener(`sessionstart`,yt),ut.addEventListener(`sessionend`,bt),this.render=function(e,t){if(t!==void 0&&t.isCamera!==!0){R(`WebGLRenderer.render: camera is not an instance of THREE.Camera.`);return}if(ie===!0)return;ae!==null&&ae.renderStart(e,t);let n=ut.enabled===!0&&ut.isPresenting===!0,r=re!==null&&(N===null||n)&&re.begin(M,N);if(e.matrixWorldAutoUpdate===!0&&e.updateMatrixWorld(),t.parent===null&&t.matrixWorldAutoUpdate===!0&&t.updateMatrixWorld(),ut.enabled===!0&&ut.isPresenting===!0&&(re===null||re.isCompositing()===!1)&&(ut.cameraAutoUpdate===!0&&ut.updateCamera(t),t=ut.getCamera()),e.isScene===!0&&e.onBeforeRender(M,e,t,N),A=Xe.get(e,j.length),A.init(t),A.state.textureUnits=Be.getTextureUnits(),j.push(A),Ae.multiplyMatrices(t.projectionMatrix,t.matrixWorldInverse),t.isArrayCamera?De.setFromArrayCamera(t):Ee.setFromProjectionMatrix(Ae,Ye,t.reversedDepth),ke=this.localClippingEnabled,Oe=Ze.init(this.clippingPlanes,ke),O=Je.get(e,ne.length),O.init(),ne.push(O),this.info.render.frame++,ut.enabled===!0&&ut.isPresenting===!0){let e=M.xr.getDepthSensingMesh();e!==null&&St(e,t,-1/0,M.sortObjects)}St(e,t,0,M.sortObjects),O.finish(),ae!==null&&ae.updateLights(A.state.lightsArray),M.sortObjects===!0&&O.sort(xe,Se),Pe=ut.enabled===!1||ut.isPresenting===!1||ut.hasDepthSensing()===!1,Pe&&et.addToRenderList(O,e),this.info.autoReset===!0&&this.info.reset(),Oe===!0&&Ze.beginShadows();let i=A.state.shadowsArray;if(Qe.render(i,e,t),Oe===!0&&Ze.endShadows(),(r&&re.hasRenderPass())===!1){let n=O.opaque,r=O.transmissive;if(A.setupLights(),t.isArrayCamera){let i=t.cameras;if(r.length>0)for(let t=0,a=i.length;t<a;t++){let a=i[t];wt(n,r,e,a)}Pe&&et.render(e);for(let t=0,n=i.length;t<n;t++){let n=i[t];Ct(O,e,n,n.viewport)}}else r.length>0&&wt(n,r,e,t),Pe&&et.render(e),Ct(O,e,t)}N!==null&&ue===0&&(Be.updateMultisampleRenderTarget(N),Be.updateRenderTargetMipmap(N)),r&&re.end(M),e.isScene===!0&&e.onAfterRender(M,e,t),st.resetDefaultState(),de=-1,fe=null,j.pop(),j.length>0?(A=j[j.length-1],Be.setTextureUnits(A.state.textureUnits),Oe===!0&&Ze.setGlobalState(M.clippingPlanes,A.state.camera)):A=null,ne.pop(),O=ne.length>0?ne[ne.length-1]:null,ae!==null&&ae.renderEnd()};function St(e,t,n,r){if(e.visible===!1)return;if(e.layers.test(t.layers)){if(e.isGroup)n=e.renderOrder;else if(e.isLOD)e.autoUpdate===!0&&e.update(t);else if(e.isLight)A.pushLight(e),e.castShadow&&A.pushShadow(e);else if(e.isSprite){let i=t.isArrayCamera?De:Ee;if(!e.frustumCulled||e.intersectsFrustum(i)){r&&Me.setFromMatrixPosition(e.matrixWorld).applyMatrix4(Ae);let i=Ge.update(e),a=e.material;a.visible&&O.push(e,i,a,n,Me.z,null,t)}}else if(e.isMesh||e.isLine||e.isPoints){let i=t.isArrayCamera?De:Ee;if(!e.frustumCulled||e.intersectsFrustum(i)){let i=Ge.update(e),a=e.material;if(r&&(e.boundingSphere===void 0?(i.boundingSphere===null&&i.computeBoundingSphere(),Me.copy(i.boundingSphere.center)):(e.boundingSphere===null&&e.computeBoundingSphere(),Me.copy(e.boundingSphere.center)),Me.applyMatrix4(e.matrixWorld).applyMatrix4(Ae)),Array.isArray(a)){let r=i.groups;for(let o=0,s=r.length;o<s;o++){let s=r[o],c=a[s.materialIndex];c&&c.visible&&O.push(e,i,c,n,Me.z,s,t)}}else a.visible&&O.push(e,i,a,n,Me.z,null,t)}}}let i=e.children;for(let e=0,a=i.length;e<a;e++)St(i[e],t,n,r)}function Ct(e,t,n,r){let{opaque:i,transmissive:a,transparent:o}=e;A.setupLightsView(n),Oe===!0&&Ze.setGlobalState(M.clippingPlanes,n),r&&F.viewport(pe.copy(r)),i.length>0&&Tt(i,t,n),a.length>0&&Tt(a,t,n),o.length>0&&Tt(o,t,n),F.buffers.depth.setTest(!0),F.buffers.depth.setMask(!0),F.buffers.color.setMask(!0),F.setPolygonOffset(!1)}function wt(e,t,n,r){if((n.isScene===!0?n.overrideMaterial:null)!==null)return;if(A.state.transmissionRenderTarget[r.id]===void 0){let e=Le.has(`EXT_color_buffer_half_float`)||Le.has(`EXT_color_buffer_float`);A.state.transmissionRenderTarget[r.id]=new tn(1,1,{generateMipmaps:!0,type:e?_:u,minFilter:l,samples:Math.max(4,Re.samples),stencilBuffer:i,resolveDepthBuffer:!1,resolveStencilBuffer:!1,storeMultisampledDepthBuffer:!1,storeMultisampledStencilBuffer:!1,colorSpace:Ht.workingColorSpace})}let a=A.state.transmissionRenderTarget[r.id],o=r.viewport||pe;a.setSize(o.z*M.transmissionResolutionScale,o.w*M.transmissionResolutionScale);let s=M.getRenderTarget(),c=M.getActiveCubeFace(),d=M.getActiveMipmapLevel();M.setRenderTarget(a),M.getClearColor(ge),_e=M.getClearAlpha(),_e<1&&M.setClearColor(16777215,.5),M.clear(),Pe&&et.render(n);let f=M.toneMapping;M.toneMapping=0;let p=r.viewport;if(r.viewport!==void 0&&(r.viewport=void 0),A.setupLightsView(r),Oe===!0&&Ze.setGlobalState(M.clippingPlanes,r),Tt(e,n,r),Be.updateMultisampleRenderTarget(a),Be.updateRenderTargetMipmap(a),Le.has(`WEBGL_multisampled_render_to_texture`)===!1){let e=!1;for(let i=0,a=t.length;i<a;i++){let{object:a,geometry:o,material:s,group:c}=t[i];if(s.side===2&&a.layers.test(r.layers)){let t=s.side;s.side=1,s.needsUpdate=!0,Et(a,n,r,o,s,c),s.side=t,s.needsUpdate=!0,e=!0}}e===!0&&(Be.updateMultisampleRenderTarget(a),Be.updateRenderTargetMipmap(a))}M.setRenderTarget(s,c,d),M.setClearColor(ge,_e),p!==void 0&&(r.viewport=p),M.toneMapping=f}function Tt(e,t,n){let r=t.isScene===!0?t.overrideMaterial:null;for(let i=0,a=e.length;i<a;i++){let a=e[i],{object:o,geometry:s,group:c}=a,l=a.material;l.allowOverride===!0&&r!==null&&(l=r),o.layers.test(n.layers)&&Et(o,t,n,s,l,c)}}function Et(e,t,n,r,i,a){ae!==null&&i.isNodeMaterial&&ae.setObject(e,i),e.onBeforeRender(M,t,n,r,i,a),e.modelViewMatrix.multiplyMatrices(n.matrixWorldInverse,e.matrixWorld),e.normalMatrix.getNormalMatrix(e.modelViewMatrix),i.onBeforeRender(M,t,n,r,e,a),i.transparent===!0&&i.side===2&&i.forceSinglePass===!1?(i.side=1,i.needsUpdate=!0,M.renderBufferDirect(n,t,r,i,e,a),i.side=0,i.needsUpdate=!0,M.renderBufferDirect(n,t,r,i,e,a),i.side=2):M.renderBufferDirect(n,t,r,i,e,a),e.onAfterRender(M,t,n,r,i,a)}function Dt(e){let t=0;for(let n of e)n.texture!==null&&t++;return t}function Ot(e,t,n){t.isScene!==!0&&(t=Ne);let r=I.get(e),i=A.state.lights,a=A.state.shadowsArray,o=i.state.version,s=Ke.getParameters(e,i.state,a,t,n,A.state.lightProbeGridArray),c=Ke.getProgramCacheKey(s),l=r.programs;r.environment=e.isMeshStandardMaterial||e.isMeshLambertMaterial||e.isMeshPhongMaterial?t.environment:null,r.fog=t.fog;let u=e.isMeshStandardMaterial||e.isMeshLambertMaterial&&!e.envMap||e.isMeshPhongMaterial&&!e.envMap;r.envMap=Ve.get(e.envMap||r.environment,u),r.envMapRotation=r.environment!==null&&e.envMap===null?t.environmentRotation:e.envMapRotation,l===void 0&&(e.addEventListener(`dispose`,pt),l=new Map,r.programs=l,r.programVariants=new Map);let d=l.get(c);if(d!==void 0){if(r.currentProgram===d&&r.lightsStateVersion===o)return jt(e,s),d}else s.uniforms=Ke.getUniforms(e),ae!==null&&e.isNodeMaterial&&ae.build(e,n,s),e.onBeforeCompile(s,M),d=Ke.acquireProgram(s,c),l.set(c,d),r.uniforms=s.uniforms;let f=r.uniforms;return(!e.isShaderMaterial&&!e.isRawShaderMaterial||e.clipping===!0)&&(f.clippingPlanes=Ze.uniform),jt(e,s),r.needsLights=B(e),r.lightsStateVersion=o,r.needsLights&&(f.ambientLightColor.value=i.state.ambient,f.lightProbe.value=i.state.probe,f.sunLights.value=i.state.sun,f.sunLightShadows.value=i.state.sunShadow,f.directionalLights.value=i.state.directional,f.directionalLightShadows.value=i.state.directionalShadow,f.spotLights.value=i.state.spot,f.spotLightShadows.value=i.state.spotShadow,f.rectAreaLights.value=i.state.rectArea,f.ltc_1.value=i.state.rectAreaLTC1,f.ltc_2.value=i.state.rectAreaLTC2,f.pointLights.value=i.state.point,f.pointLightShadows.value=i.state.pointShadow,f.hemisphereLights.value=i.state.hemi,f.sunShadowMatrix.value=i.state.sunShadowMatrix,f.sunShadowCascade.value=i.state.sunShadowCascade,f.directionalShadowMatrix.value=i.state.directionalShadowMatrix,f.spotLightMatrix.value=i.state.spotLightMatrix,f.spotLightMap.value=i.state.spotLightMap,f.pointShadowMatrix.value=i.state.pointShadowMatrix),r.numLightProbeGrids=Dt(A.state.lightProbeGridArray),r.currentProgram=d,r.uniformsList=null,d}function kt(e,t,n,r,i){let a=I.get(e),o=a.currentProgram.id+`,`+r+`,`+i,s=a.programVariants.get(o);return s===void 0?(s=Ot(e,t,n),a.programVariants.set(o,s)):(a.currentProgram=s,a.uniformsList=null,a.outputColorSpace=r,a.toneMapping=i),s}function At(e){if(e.uniformsList===null){let t=e.currentProgram.getUniforms();e.uniformsList=bu.seqWithValue(t.seq,e.uniforms)}return e.uniformsList}function jt(e,t){let n=I.get(e);n.outputColorSpace=t.outputColorSpace,n.batching=t.batching,n.batchingColor=t.batchingColor,n.instancing=t.instancing,n.instancingColor=t.instancingColor,n.instancingMorph=t.instancingMorph,n.skinning=t.skinning,n.morphTargets=t.morphTargets,n.morphNormals=t.morphNormals,n.morphColors=t.morphColors,n.morphTargetsCount=t.morphTargetsCount,n.numClippingPlanes=t.numClippingPlanes,n.numIntersection=t.numClipIntersection,n.vertexAlphas=t.vertexAlphas,n.vertexTangents=t.vertexTangents,n.toneMapping=t.toneMapping}function Mt(e,t,n,r,i){t.isScene!==!0&&(t=Ne),Be.resetTextureUnits();let a=t.fog,o=r.isMeshStandardMaterial||r.isMeshLambertMaterial||r.isMeshPhongMaterial?t.environment:null,s=N===null?M.outputColorSpace:N.isXRRenderTarget===!0?N.texture.colorSpace:Ht.workingColorSpace,c=r.isMeshStandardMaterial||r.isMeshLambertMaterial&&!r.envMap||r.isMeshPhongMaterial&&!r.envMap,l=Ve.get(r.envMap||o,c),u=r.vertexColors===!0&&!!n.attributes.color&&n.attributes.color.itemSize===4,d=!!n.attributes.tangent&&(!!r.normalMap||r.anisotropy>0),f=!!n.morphAttributes.position,p=!!n.morphAttributes.normal,m=!!n.morphAttributes.color,h=0;r.toneMapped&&(N===null||N.isXRRenderTarget===!0)&&(h=M.toneMapping);let g=n.morphAttributes.position||n.morphAttributes.normal||n.morphAttributes.color,_=g===void 0?0:g.length,v=I.get(r),y=A.state.lights;if(Oe===!0&&(ke===!0||e!==fe)){let t=e===fe&&r.id===de;Ze.setState(r,e,t)}let b=!1,x=!1;r.version===v.__version?v.needsLights&&v.lightsStateVersion!==y.state.version||i.isBatchedMesh&&v.batching===!1||!i.isBatchedMesh&&v.batching===!0||i.isBatchedMesh&&v.batchingColor===!0&&i._colorsTexture===null||i.isBatchedMesh&&v.batchingColor===!1&&i._colorsTexture!==null||i.isInstancedMesh&&v.instancing===!1||!i.isInstancedMesh&&v.instancing===!0||i.isSkinnedMesh&&v.skinning===!1||!i.isSkinnedMesh&&v.skinning===!0||i.isInstancedMesh&&v.instancingColor===!0&&i.instanceColor===null||i.isInstancedMesh&&v.instancingColor===!1&&i.instanceColor!==null||i.isInstancedMesh&&v.instancingMorph===!0&&i.morphTexture===null||i.isInstancedMesh&&v.instancingMorph===!1&&i.morphTexture!==null?b=!0:v.envMap===l?r.fog===!0&&v.fog!==a||v.numClippingPlanes!==void 0&&(v.numClippingPlanes!==Ze.numPlanes||v.numIntersection!==Ze.numIntersection)?b=!0:v.vertexAlphas===u&&v.vertexTangents===d&&v.morphTargets===f&&v.morphNormals===p&&v.morphColors===m&&v.morphTargetsCount===_&&v.numLightProbeGrids===Dt(A.state.lightProbeGridArray)?(v.outputColorSpace!==s||v.toneMapping!==h)&&(x=!0):b=!0:b=!0:(b=!0,v.__version=r.version);let S=v.currentProgram;(b===!0||x===!0)&&(S=x===!0?kt(r,t,i,s,h):Ot(r,t,i),ae&&r.isNodeMaterial&&ae.onUpdateProgram(r,S,v));let C=!1,w=!1,T=!1,E=S.getUniforms(),O=v.uniforms;if(F.useProgram(S.program)&&(C=!0,w=!0,T=!0),r.id!==de&&(de=r.id,w=!0),C||fe!==e){F.buffers.depth.getReversed()&&e.reversedDepth!==!0&&(e._reversedDepth=!0,e.updateProjectionMatrix()),E.setValue(P,`projectionMatrix`,e.projectionMatrix),E.setValue(P,`viewMatrix`,e.matrixWorldInverse);let t=E.map.cameraPosition;t!==void 0&&t.setValue(P,je.setFromMatrixPosition(e.matrixWorld)),Re.logarithmicDepthBuffer&&E.setValue(P,`logDepthBufFC`,2/(Math.log(e.far+1)/Math.LN2)),(r.isMeshPhongMaterial||r.isMeshToonMaterial||r.isMeshLambertMaterial||r.isMeshBasicMaterial||r.isMeshStandardMaterial||r.isShaderMaterial)&&E.setValue(P,`isOrthographic`,e.isOrthographicCamera===!0),fe!==e&&(fe=e,w=!0,T=!0)}if(v.needsLights&&(y.state.sunShadowMap.length>0&&E.setValue(P,`sunShadowMap`,y.state.sunShadowMap,Be),y.state.directionalShadowMap.length>0&&E.setValue(P,`directionalShadowMap`,y.state.directionalShadowMap,Be),y.state.spotShadowMap.length>0&&E.setValue(P,`spotShadowMap`,y.state.spotShadowMap,Be),y.state.pointShadowMap.length>0&&E.setValue(P,`pointShadowMap`,y.state.pointShadowMap,Be)),i.isSkinnedMesh){E.setOptional(P,i,`bindMatrix`),E.setOptional(P,i,`bindMatrixInverse`);let e=i.skeleton;e&&(e.boneTexture===null&&e.computeBoneTexture(),E.setValue(P,`boneTexture`,e.boneTexture,Be))}i.isBatchedMesh&&(E.setOptional(P,i,`batchingTexture`),E.setValue(P,`batchingTexture`,i._matricesTexture,Be),E.setOptional(P,i,`batchingIdTexture`),E.setValue(P,`batchingIdTexture`,i._indirectTexture,Be),E.setOptional(P,i,`batchingColorTexture`),i._colorsTexture!==null&&E.setValue(P,`batchingColorTexture`,i._colorsTexture,Be));let k=n.morphAttributes;if((k.position!==void 0||k.normal!==void 0||k.color!==void 0)&&nt.update(i,n,S),(w||v.receiveShadow!==i.receiveShadow)&&(v.receiveShadow=i.receiveShadow,E.setValue(P,`receiveShadow`,i.receiveShadow)),(r.isMeshStandardMaterial||r.isMeshLambertMaterial||r.isMeshPhongMaterial)&&r.envMap===null&&t.environment!==null&&(O.envMapIntensity.value=t.environmentIntensity),O.dfgLUT!==void 0&&(O.dfgLUT.value=Ld()),w){if(E.setValue(P,`toneMappingExposure`,M.toneMappingExposure),v.needsLights&&Nt(O,T),a&&r.fog===!0&&qe.refreshFogUniforms(O,a),qe.refreshMaterialUniforms(O,r,be,ye,A.state.transmissionRenderTarget[e.id]),v.needsLights&&v.numLightProbeGrids>0){let e=D,t=0;for(let n of A.state.lightProbeGridArray)n.texture!==null&&(e.textures[t]=n.texture,e.min[t]=n.boundingBox.min,e.max[t]=n.boundingBox.max,e.resolution[t]=n.resolution,t++);for(let n in e)e[n].length=t;O.probesSH.value=e.textures,O.probesMin.value=e.min,O.probesMax.value=e.max,O.probesResolution.value=e.resolution}bu.upload(P,At(v),O,Be)}if(r.isShaderMaterial&&r.uniformsNeedUpdate===!0&&(bu.upload(P,At(v),O,Be),r.uniformsNeedUpdate=!1),r.isSpriteMaterial&&E.setValue(P,`center`,i.center),E.setValue(P,`modelViewMatrix`,i.modelViewMatrix),E.setValue(P,`normalMatrix`,i.normalMatrix),E.setValue(P,`modelMatrix`,i.matrixWorld),r.uniformsGroups!==void 0){let e=r.uniformsGroups;for(let t=0,n=e.length;t<n;t++){let n=e[t];ct.update(n,S),ct.bind(n,S)}}return S}function Nt(e,t){e.ambientLightColor.needsUpdate=t,e.lightProbe.needsUpdate=t,e.sunLights.needsUpdate=t,e.sunLightShadows.needsUpdate=t,e.directionalLights.needsUpdate=t,e.directionalLightShadows.needsUpdate=t,e.pointLights.needsUpdate=t,e.pointLightShadows.needsUpdate=t,e.spotLights.needsUpdate=t,e.spotLightShadows.needsUpdate=t,e.rectAreaLights.needsUpdate=t,e.hemisphereLights.needsUpdate=t}function B(e){return e.isMeshLambertMaterial||e.isMeshToonMaterial||e.isMeshPhongMaterial||e.isMeshStandardMaterial||e.isShadowMaterial||e.isShaderMaterial&&e.lights===!0}this.getActiveCubeFace=function(){return le},this.getActiveMipmapLevel=function(){return ue},this.getRenderTarget=function(){return N},this.setRenderTargetTextures=function(e,t,n){let r=I.get(e);r.__autoAllocateDepthBuffer=e.resolveDepthBuffer===!1,r.__autoAllocateDepthBuffer===!1&&(r.__useRenderToTexture=!1),I.get(e.texture).__webglTexture=t,I.get(e.depthTexture).__webglTexture=r.__autoAllocateDepthBuffer?void 0:n,r.__hasExternalTextures=!0},this.setRenderTargetFramebuffer=function(e,t){let n=I.get(e);n.__webglFramebuffer=t,n.__useDefaultFramebuffer=t===void 0},this.setRenderTarget=function(e,t=0,n=0){N=e,le=t,ue=n;let r=null,i=!1,a=!1;if(e){let o=I.get(e);if(o.__useDefaultFramebuffer!==void 0){F.bindFramebuffer(P.FRAMEBUFFER,o.__webglFramebuffer),pe.copy(e.viewport),me.copy(e.scissor),he=e.scissorTest,F.viewport(pe),F.scissor(me),F.setScissorTest(he),de=-1;return}if(o.__webglFramebuffer===void 0)Be.setupRenderTarget(e);else if(o.__hasExternalTextures)Be.rebindTextures(e,I.get(e.texture).__webglTexture,I.get(e.depthTexture).__webglTexture);else if(e.depthBuffer){let t=e.depthTexture;if(o.__boundDepthTexture!==t){if(t!==null&&I.has(t)&&(e.width!==t.image.width||e.height!==t.image.height))throw Error(`THREE.WebGLRenderer: Attached DepthTexture is initialized to the incorrect size.`);Be.setupDepthRenderbuffer(e)}}let s=e.texture;(s.isData3DTexture||s.isDataArrayTexture||s.isCompressedArrayTexture)&&(a=!0);let c=I.get(e).__webglFramebuffer;e.isWebGLCubeRenderTarget?(r=Array.isArray(c[t])?c[t][n]:c[t],i=!0):r=e.samples>0&&Be.useMultisampledRTT(e)===!1?I.get(e).__webglMultisampledFramebuffer:Array.isArray(c)?c[n]:c,pe.copy(e.viewport),me.copy(e.scissor),he=e.scissorTest}else pe.copy(Ce).multiplyScalar(be).floor(),me.copy(we).multiplyScalar(be).floor(),he=Te;if(n!==0&&(r=oe),F.bindFramebuffer(P.FRAMEBUFFER,r)&&F.drawBuffers(e,r),F.viewport(pe),F.scissor(me),F.setScissorTest(he),i){let r=I.get(e.texture);P.framebufferTexture2D(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_CUBE_MAP_POSITIVE_X+t,r.__webglTexture,n)}else if(a){let r=t;for(let t=0;t<e.textures.length;t++){let i=I.get(e.textures[t]);P.framebufferTextureLayer(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0+t,i.__webglTexture,n,r)}}else if(e!==null&&n!==0){let t=I.get(e.texture);P.framebufferTexture2D(P.FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,t.__webglTexture,n)}de=-1};function Pt(e){let t=I.get(e);return(t.__readFormat!==e.format||t.__readType!==e.type)&&(t.__readFormat=e.format,t.__readType=e.type,t.__formatReadable=Re.textureFormatReadable(e.format),t.__typeReadable=Re.textureTypeReadable(e.type)),t}this.readRenderTargetPixels=function(e,t,n,r,i,a,o,s=0){if(!(e&&e.isWebGLRenderTarget)){R(`WebGLRenderer.readRenderTargetPixels: renderTarget is not THREE.WebGLRenderTarget.`);return}let c=I.get(e).__webglFramebuffer;if(e.isWebGLCubeRenderTarget&&o!==void 0&&(c=c[o],Array.isArray(c)&&(c=c[0])),c){F.bindFramebuffer(P.FRAMEBUFFER,c);try{let o=e.textures[s],c=o.format,l=o.type;e.textures.length>1&&P.readBuffer(P.COLOR_ATTACHMENT0+s);let u=Pt(o);if(u.__formatReadable===!1){R(`WebGLRenderer.readRenderTargetPixels: renderTarget is not in RGBA or implementation defined format.`);return}if(u.__typeReadable===!1){R(`WebGLRenderer.readRenderTargetPixels: renderTarget is not in UnsignedByteType or implementation defined type.`);return}t>=0&&t<=e.width-r&&n>=0&&n<=e.height-i&&P.readPixels(t,n,r,i,ot.convert(c),ot.convert(l),a)}finally{let e=N===null?null:I.get(N).__webglFramebuffer;F.bindFramebuffer(P.FRAMEBUFFER,e)}}},this.readRenderTargetPixelsAsync=async function(e,t,n,r,i,a,o,s=0){if(!(e&&e.isWebGLRenderTarget))throw Error(`THREE.WebGLRenderer.readRenderTargetPixels: renderTarget is not THREE.WebGLRenderTarget.`);let c=I.get(e).__webglFramebuffer;if(e.isWebGLCubeRenderTarget&&o!==void 0&&(c=c[o],Array.isArray(c)&&(c=c[0])),c){if(t>=0&&t<=e.width-r&&n>=0&&n<=e.height-i){F.bindFramebuffer(P.FRAMEBUFFER,c);let o=e.textures[s],l=o.format,u=o.type;e.textures.length>1&&P.readBuffer(P.COLOR_ATTACHMENT0+s);let d=Pt(o);if(d.__formatReadable===!1)throw Error(`THREE.WebGLRenderer.readRenderTargetPixelsAsync: renderTarget is not in RGBA or implementation defined format.`);if(d.__typeReadable===!1)throw Error(`THREE.WebGLRenderer.readRenderTargetPixelsAsync: renderTarget is not in UnsignedByteType or implementation defined type.`);let f=P.createBuffer();P.bindBuffer(P.PIXEL_PACK_BUFFER,f),P.bufferData(P.PIXEL_PACK_BUFFER,a.byteLength,P.STREAM_READ),P.readPixels(t,n,r,i,ot.convert(l),ot.convert(u),0),P.bindBuffer(P.PIXEL_PACK_BUFFER,null);let p=N===null?null:I.get(N).__webglFramebuffer;F.bindFramebuffer(P.FRAMEBUFFER,p);let m=P.fenceSync(P.SYNC_GPU_COMMANDS_COMPLETE,0);return P.flush(),await it(P,m,4),P.bindBuffer(P.PIXEL_PACK_BUFFER,f),P.getBufferSubData(P.PIXEL_PACK_BUFFER,0,a),P.bindBuffer(P.PIXEL_PACK_BUFFER,null),P.deleteBuffer(f),P.deleteSync(m),a}throw Error(`THREE.WebGLRenderer.readRenderTargetPixelsAsync: requested read bounds are out of range.`)}},this.copyFramebufferToTexture=function(e,t=null,n=0){let r=2**-n,i=Math.floor(e.image.width*r),a=Math.floor(e.image.height*r),o=t===null?0:t.x,s=t===null?0:t.y;Be.setTexture2D(e,0),P.copyTexSubImage2D(P.TEXTURE_2D,n,0,0,o,s,i,a),F.unbindTexture()},this.copyTextureToTexture=function(e,t,n=null,r=null,i=0,a=0){let o,s,c,l,u,d,f,p,m,h=e.isCompressedTexture?e.mipmaps[a]:e.image;if(n!==null)o=n.max.x-n.min.x,s=n.max.y-n.min.y,c=n.isBox3?n.max.z-n.min.z:1,l=n.min.x,u=n.min.y,d=n.isBox3?n.min.z:0;else{let t=2**-i;o=Math.floor(h.width*t),s=Math.floor(h.height*t),c=e.isDataArrayTexture?h.depth:e.isData3DTexture?Math.floor(h.depth*t):1,l=0,u=0,d=0}r===null?(f=0,p=0,m=0):(f=r.x,p=r.y,m=r.z);let g=ot.convert(t.format),_=ot.convert(t.type),v;t.isData3DTexture?(Be.setTexture3D(t,0),v=P.TEXTURE_3D):t.isDataArrayTexture||t.isCompressedArrayTexture?(Be.setTexture2DArray(t,0),v=P.TEXTURE_2D_ARRAY):(Be.setTexture2D(t,0),v=P.TEXTURE_2D),F.activeTexture(P.TEXTURE0),F.pixelStorei(P.UNPACK_FLIP_Y_WEBGL,t.flipY),F.pixelStorei(P.UNPACK_PREMULTIPLY_ALPHA_WEBGL,t.premultiplyAlpha),F.pixelStorei(P.UNPACK_ALIGNMENT,t.unpackAlignment);let y=F.getParameter(P.UNPACK_ROW_LENGTH),b=F.getParameter(P.UNPACK_IMAGE_HEIGHT),x=F.getParameter(P.UNPACK_SKIP_PIXELS),S=F.getParameter(P.UNPACK_SKIP_ROWS),C=F.getParameter(P.UNPACK_SKIP_IMAGES);F.pixelStorei(P.UNPACK_ROW_LENGTH,h.width),F.pixelStorei(P.UNPACK_IMAGE_HEIGHT,h.height),F.pixelStorei(P.UNPACK_SKIP_PIXELS,l),F.pixelStorei(P.UNPACK_SKIP_ROWS,u),F.pixelStorei(P.UNPACK_SKIP_IMAGES,d);let w=e.isDataArrayTexture||e.isData3DTexture,T=t.isDataArrayTexture||t.isData3DTexture;if(e.isDepthTexture){let n=I.get(e),r=I.get(t),h=I.get(n.__renderTarget),g=I.get(r.__renderTarget);F.bindFramebuffer(P.READ_FRAMEBUFFER,h.__webglFramebuffer),F.bindFramebuffer(P.DRAW_FRAMEBUFFER,g.__webglFramebuffer);for(let n=0;n<c;n++)w&&(P.framebufferTextureLayer(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,I.get(e).__webglTexture,i,d+n),P.framebufferTextureLayer(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,I.get(t).__webglTexture,a,m+n)),P.blitFramebuffer(l,u,l+o,u+s,f,p,f+o,p+s,P.DEPTH_BUFFER_BIT,P.NEAREST);F.bindFramebuffer(P.READ_FRAMEBUFFER,null),F.bindFramebuffer(P.DRAW_FRAMEBUFFER,null)}else if(i!==0||e.isRenderTargetTexture||I.has(e)){let n=I.get(e),r=I.get(t);F.bindFramebuffer(P.READ_FRAMEBUFFER,se),F.bindFramebuffer(P.DRAW_FRAMEBUFFER,ce);for(let e=0;e<c;e++)w?P.framebufferTextureLayer(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,n.__webglTexture,i,d+e):P.framebufferTexture2D(P.READ_FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,n.__webglTexture,i),T?P.framebufferTextureLayer(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,r.__webglTexture,a,m+e):P.framebufferTexture2D(P.DRAW_FRAMEBUFFER,P.COLOR_ATTACHMENT0,P.TEXTURE_2D,r.__webglTexture,a),i===0?T?P.copyTexSubImage3D(v,a,f,p,m+e,l,u,o,s):P.copyTexSubImage2D(v,a,f,p,l,u,o,s):P.blitFramebuffer(l,u,l+o,u+s,f,p,f+o,p+s,P.COLOR_BUFFER_BIT,P.NEAREST);F.bindFramebuffer(P.READ_FRAMEBUFFER,null),F.bindFramebuffer(P.DRAW_FRAMEBUFFER,null)}else T?e.isDataTexture||e.isData3DTexture?P.texSubImage3D(v,a,f,p,m,o,s,c,g,_,h.data):t.isCompressedArrayTexture?P.compressedTexSubImage3D(v,a,f,p,m,o,s,c,g,h.data):P.texSubImage3D(v,a,f,p,m,o,s,c,g,_,h):e.isDataTexture?P.texSubImage2D(P.TEXTURE_2D,a,f,p,o,s,g,_,h.data):e.isCompressedTexture?P.compressedTexSubImage2D(P.TEXTURE_2D,a,f,p,h.width,h.height,g,h.data):P.texSubImage2D(P.TEXTURE_2D,a,f,p,o,s,g,_,h);F.pixelStorei(P.UNPACK_ROW_LENGTH,y),F.pixelStorei(P.UNPACK_IMAGE_HEIGHT,b),F.pixelStorei(P.UNPACK_SKIP_PIXELS,x),F.pixelStorei(P.UNPACK_SKIP_ROWS,S),F.pixelStorei(P.UNPACK_SKIP_IMAGES,C),a===0&&t.generateMipmaps===!0&&t.mipmapsAutoUpdate===!0&&P.generateMipmap(v),F.unbindTexture()},this.initRenderTarget=function(e){I.get(e).__webglFramebuffer===void 0&&Be.setupRenderTarget(e)},this.initTexture=function(e){e.isCubeTexture?Be.setTextureCube(e,0):e.isData3DTexture?Be.setTexture3D(e,0):e.isDataArrayTexture||e.isCompressedArrayTexture?Be.setTexture2DArray(e,0):Be.setTexture2D(e,0),F.unbindTexture()},this.resetState=function(){le=0,ue=0,N=null,F.reset(),st.reset()},typeof __THREE_DEVTOOLS__<`u`&&__THREE_DEVTOOLS__.dispatchEvent(new CustomEvent(`observe`,{detail:this}))}get coordinateSystem(){return Ye}get outputColorSpace(){return this._outputColorSpace}set outputColorSpace(e){this._outputColorSpace=e;let t=this.getContext();t.drawingBufferColorSpace=Ht._getDrawingBufferColorSpace(e),t.unpackColorSpace=Ht._getUnpackColorSpace()}},zd=class extends Bn{constructor(){super(),this.name=`RoomEnvironment`,this.position.y=-3.5;let e=new J;e.deleteAttribute(`uv`);let t=new X({side:1}),n=new X,r=new nc(16777215,900,28,2);r.position.set(.418,16.199,.3),this.add(r);let i=new q(e,t);i.position.set(-.757,13.219,.717),i.scale.set(31.713,28.305,28.591),this.add(i);let a=new Ii(e,n,6),o=new jn;o.position.set(-10.906,2.009,1.846),o.rotation.set(0,-.195,0),o.scale.set(2.328,7.905,4.651),o.updateMatrix(),a.setMatrixAt(0,o.matrix),o.position.set(-5.607,-.754,-.758),o.rotation.set(0,.994,0),o.scale.set(1.97,1.534,3.955),o.updateMatrix(),a.setMatrixAt(1,o.matrix),o.position.set(6.167,.857,7.803),o.rotation.set(0,.561,0),o.scale.set(3.927,6.285,3.687),o.updateMatrix(),a.setMatrixAt(2,o.matrix),o.position.set(-2.017,.018,6.124),o.rotation.set(0,.333,0),o.scale.set(2.002,4.566,2.064),o.updateMatrix(),a.setMatrixAt(3,o.matrix),o.position.set(2.291,-.756,-2.621),o.rotation.set(0,-.286,0),o.scale.set(1.546,1.552,1.496),o.updateMatrix(),a.setMatrixAt(4,o.matrix),o.position.set(-2.193,-.369,-5.547),o.rotation.set(0,.516,0),o.scale.set(3.875,3.487,2.986),o.updateMatrix(),a.setMatrixAt(5,o.matrix),this.add(a);let s=new q(e,Bd(50));s.position.set(-16.116,14.37,8.208),s.scale.set(.1,2.428,2.739),this.add(s);let c=new q(e,Bd(50));c.position.set(-16.109,18.021,-8.207),c.scale.set(.1,2.425,2.751),this.add(c);let l=new q(e,Bd(17));l.position.set(14.904,12.198,-1.832),l.scale.set(.15,4.265,6.331),this.add(l);let u=new q(e,Bd(43));u.position.set(-.462,8.89,14.52),u.scale.set(4.38,5.441,.088),this.add(u);let d=new q(e,Bd(20));d.position.set(3.235,11.486,-12.541),d.scale.set(2.5,2,.1),this.add(d);let f=new q(e,Bd(100));f.position.set(0,20,0),f.scale.set(1,.1,1),this.add(f)}dispose(){let e=new Set;this.traverse(t=>{t.isMesh&&(e.add(t.geometry),e.add(t.material))});for(let t of e)t.dispose()}};function Bd(e){return new $o({color:0,emissive:16777215,emissiveIntensity:e})}function Vd(e,t=1e-4){t=Math.max(t,2**-52);let n={},r=e.getIndex(),i=e.getAttribute(`position`),a=r?r.count:i.count,o=0,s=Object.keys(e.attributes),c=[],l=new Map,u=[],d=[`getX`,`getY`,`getZ`,`getW`],f=t*.5,p=10**Math.log10(1/t),m=f*p;for(let t=0;t<a;t++){let i=r?r.getX(t):t,a=``;for(let t=0,n=s.length;t<n;t++){let n=s[t],r=e.getAttribute(n),o=r.itemSize;for(let e=0;e<o;e++)a+=`${Math.trunc(r[d[e]](i)*p+m)},`}a in n?u.push(n[a]):(c.push(i),n[a]=o,u.push(o),o++)}let h=e.clone();for(let t in e.attributes)h.setAttribute(t,Ud(e.attributes[t],c,l));for(let t in e.morphAttributes)h.morphAttributes[t]=e.morphAttributes[t].map(e=>Ud(e,c,l));return h.setIndex(u),h}function Hd(e,t){if(t===0)return console.warn(`THREE.BufferGeometryUtils.toTrianglesDrawMode(): Geometry already defined as triangles.`),e;if(t===2||t===1){let n=e.getIndex();if(n===null){let t=[],r=e.getAttribute(`position`);if(r!==void 0){for(let e=0;e<r.count;e++)t.push(e);e.setIndex(t),n=e.getIndex()}else return console.error(`THREE.BufferGeometryUtils.toTrianglesDrawMode(): Undefined position attribute. Processing not possible.`),e}let r=n.count-2,i=[];if(t===2)for(let e=1;e<=r;e++)i.push(n.getX(0)),i.push(n.getX(e)),i.push(n.getX(e+1));else for(let e=0;e<r;e++)e%2==0?(i.push(n.getX(e)),i.push(n.getX(e+1)),i.push(n.getX(e+2))):(i.push(n.getX(e+2)),i.push(n.getX(e+1)),i.push(n.getX(e)));return i.length/3!==r&&console.error(`THREE.BufferGeometryUtils.toTrianglesDrawMode(): Unable to generate correct amount of triangles.`),e.setIndex(i),e.clearGroups(),e}return console.error(`THREE.BufferGeometryUtils.toTrianglesDrawMode(): Unknown draw mode:`,t),e}function Ud(e,t,n=new Map){let r=e.isInterleavedBufferAttribute,i=r?e.data:e,a=r?i.stride:e.itemSize,o=r?n.get(i):void 0;if(o===void 0){let s=new i.array.constructor(t.length*a);for(let e=0;e<t.length;e++)for(let n=0;n<a;n++)s[e*a+n]=i.array[t[e]*a+n];o=r?new i.constructor(s,a,i.meshPerAttribute):new e.constructor(s,e.itemSize,e.normalized,e.meshPerAttribute),o.setUsage(i.usage),r&&n.set(i,o)}let s=r?new e.constructor(o,e.itemSize,e.offset,e.normalized):o;return s.name=e.name,r||(s.gpuType=e.gpuType),s}function Wd(e){let t=new Map,n=new Map,r=e.clone();return Gd(e,r,function(e,r){t.set(r,e),n.set(e,r)}),r.traverse(function(e){if(!e.isSkinnedMesh)return;let r=e,i=t.get(e),a=i.skeleton.bones;r.skeleton=i.skeleton.clone(),r.bindMatrix.copy(i.bindMatrix),r.skeleton.bones=a.map(function(e){return n.get(e)}),r.bind(r.skeleton,r.bindMatrix)}),r}function Gd(e,t,n){n(e,t);for(let r=0;r<e.children.length;r++)Gd(e.children[r],t.children[r],n)}var Kd=class extends js{constructor(e){super(e),this.dracoLoader=null,this.ktx2Loader=null,this.meshoptDecoder=null,this.pluginCallbacks=[],this.register(function(e){return new $d(e)}),this.register(function(e){return new ef(e)}),this.register(function(e){return new tf(e)}),this.register(function(e){return new df(e)}),this.register(function(e){return new ff(e)}),this.register(function(e){return new pf(e)}),this.register(function(e){return new rf(e)}),this.register(function(e){return new af(e)}),this.register(function(e){return new of(e)}),this.register(function(e){return new sf(e)}),this.register(function(e){return new Qd(e)}),this.register(function(e){return new cf(e)}),this.register(function(e){return new nf(e)}),this.register(function(e){return new uf(e)}),this.register(function(e){return new lf(e)}),this.register(function(e){return new Xd(e)}),this.register(function(e){return new mf(e,Yd.EXT_MESHOPT_COMPRESSION)}),this.register(function(e){return new mf(e,Yd.KHR_MESHOPT_COMPRESSION)}),this.register(function(e){return new hf(e)})}load(e,t,n,r){let i=this,a;if(this.resourcePath!==``)a=this.resourcePath;else if(this.path!==``){let t=sc.extractUrlBase(e);a=sc.resolveURL(t,this.path)}else a=sc.extractUrlBase(e);this.manager.itemStart(e);let o=function(t){r?r(t):console.error(t),i.manager.itemError(e),i.manager.itemEnd(e)},s=new Ps(this.manager);s.setPriority(this.priority),s.setCache(this.cache),s.setPath(this.path),s.setResponseType(`arraybuffer`),s.setRequestHeader(this.requestHeader),s.setWithCredentials(this.withCredentials),s.load(e,function(n){try{i.parse(n,a,function(n){t(n),i.manager.itemEnd(e)},o)}catch(e){o(e)}},n,o)}setDRACOLoader(e){return this.dracoLoader=e,this}setKTX2Loader(e){return this.ktx2Loader=e,this}setMeshoptDecoder(e){return this.meshoptDecoder=e,this}register(e){return this.pluginCallbacks.indexOf(e)===-1&&this.pluginCallbacks.push(e),this}unregister(e){return this.pluginCallbacks.indexOf(e)!==-1&&this.pluginCallbacks.splice(this.pluginCallbacks.indexOf(e),1),this}parse(e,t,n,r){let i,a={},o={},s=new TextDecoder;if(typeof e==`string`)i=JSON.parse(e);else if(e instanceof ArrayBuffer){if(s.decode(new Uint8Array(e,0,4))===gf){try{a[Yd.KHR_BINARY_GLTF]=new yf(e)}catch(e){r&&r(e);return}i=JSON.parse(a[Yd.KHR_BINARY_GLTF].content)}else i=JSON.parse(s.decode(e))}else i=e;if(i.asset===void 0||i.asset.version[0]<2){r&&r(Error(`THREE.GLTFLoader: Unsupported asset. glTF versions >=2.0 are supported.`));return}let c=new Gf(i,{path:t||this.resourcePath||``,crossOrigin:this.crossOrigin,priority:this.priority,cache:this.cache,withCredentials:this.withCredentials,requestHeader:this.requestHeader,manager:this.manager,ktx2Loader:this.ktx2Loader,meshoptDecoder:this.meshoptDecoder});c.fileLoader.setRequestHeader(this.requestHeader);for(let e=0;e<this.pluginCallbacks.length;e++){let t=this.pluginCallbacks[e](c);t.name||console.error(`THREE.GLTFLoader: Invalid plugin found: missing name`),o[t.name]=t,a[t.name]=!0}if(i.extensionsUsed)for(let e=0;e<i.extensionsUsed.length;++e){let t=i.extensionsUsed[e],n=i.extensionsRequired||[];switch(t){case Yd.KHR_MATERIALS_UNLIT:a[t]=new Zd;break;case Yd.KHR_DRACO_MESH_COMPRESSION:a[t]=new bf(i,this.dracoLoader);break;case Yd.KHR_TEXTURE_TRANSFORM:a[t]=new xf;break;case Yd.KHR_MESH_QUANTIZATION:a[t]=new Sf;break;default:n.indexOf(t)>=0&&o[t]===void 0&&console.warn(`THREE.GLTFLoader: Unknown extension "`+t+`".`)}}c.setExtensions(a),c.setPlugins(o),c.parse(n,r)}parseAsync(e,t){let n=this;return new Promise(function(r,i){n.parse(e,t,r,i)})}};function qd(){let e={};return{get:function(t){return e[t]},add:function(t,n){e[t]=n},remove:function(t){delete e[t]},removeAll:function(){e={}}}}function Jd(e,t,n){let r=e.json.materials[t];return r.extensions&&r.extensions[n]?r.extensions[n]:null}var Yd={KHR_BINARY_GLTF:`KHR_binary_glTF`,KHR_DRACO_MESH_COMPRESSION:`KHR_draco_mesh_compression`,KHR_LIGHTS_PUNCTUAL:`KHR_lights_punctual`,KHR_MATERIALS_CLEARCOAT:`KHR_materials_clearcoat`,KHR_MATERIALS_DIFFUSE_ROUGHNESS:`KHR_materials_diffuse_roughness`,KHR_MATERIALS_DISPERSION:`KHR_materials_dispersion`,KHR_MATERIALS_IOR:`KHR_materials_ior`,KHR_MATERIALS_SHEEN:`KHR_materials_sheen`,KHR_MATERIALS_SPECULAR:`KHR_materials_specular`,KHR_MATERIALS_TRANSMISSION:`KHR_materials_transmission`,KHR_MATERIALS_IRIDESCENCE:`KHR_materials_iridescence`,KHR_MATERIALS_ANISOTROPY:`KHR_materials_anisotropy`,KHR_MATERIALS_UNLIT:`KHR_materials_unlit`,KHR_MATERIALS_VOLUME:`KHR_materials_volume`,KHR_TEXTURE_BASISU:`KHR_texture_basisu`,KHR_TEXTURE_TRANSFORM:`KHR_texture_transform`,KHR_MESH_QUANTIZATION:`KHR_mesh_quantization`,KHR_MATERIALS_EMISSIVE_STRENGTH:`KHR_materials_emissive_strength`,EXT_MATERIALS_BUMP:`EXT_materials_bump`,EXT_TEXTURE_WEBP:`EXT_texture_webp`,EXT_TEXTURE_AVIF:`EXT_texture_avif`,EXT_MESHOPT_COMPRESSION:`EXT_meshopt_compression`,KHR_MESHOPT_COMPRESSION:`KHR_meshopt_compression`,EXT_MESH_GPU_INSTANCING:`EXT_mesh_gpu_instancing`},Xd=class{constructor(e){this.parser=e,this.name=Yd.KHR_LIGHTS_PUNCTUAL,this.cache={refs:{},uses:{}}}_markDefs(){let e=this.parser,t=this.parser.json.nodes||[];for(let n=0,r=t.length;n<r;n++){let r=t[n];r.extensions&&r.extensions[this.name]&&r.extensions[this.name].light!==void 0&&e._addNodeRef(this.cache,r.extensions[this.name].light)}}_loadLight(e){let t=this.parser,n=`light:`+e,r=t.cache.get(n);if(r)return r;let i=t.json,a=((i.extensions&&i.extensions[this.name]||{}).lights||[])[e],o,s=new W(16777215);a.color!==void 0&&s.setRGB(a.color[0],a.color[1],a.color[2],Ue);let c=a.range===void 0?0:a.range;switch(a.type){case`directional`:o=new ac(s),o.target.position.set(0,0,-1),o.add(o.target);break;case`point`:o=new nc(s),o.distance=c;break;case`spot`:o=new ec(s),o.distance=c,a.spot=a.spot||{},a.spot.innerConeAngle=a.spot.innerConeAngle===void 0?0:a.spot.innerConeAngle,a.spot.outerConeAngle=a.spot.outerConeAngle===void 0?Math.PI/4:a.spot.outerConeAngle,o.angle=a.spot.outerConeAngle,o.penumbra=1-a.spot.innerConeAngle/a.spot.outerConeAngle,o.target.position.set(0,0,-1),o.add(o.target);break;default:throw Error(`THREE.GLTFLoader: Unexpected light type: `+a.type)}return o.position.set(0,0,0),Lf(o,a),a.intensity!==void 0&&(o.intensity=a.intensity),o.name=t.createUniqueName(a.name||`light_`+e),r=Promise.resolve(o),t.cache.add(n,r),r}getDependency(e,t){if(e===`light`)return this._loadLight(t)}createNodeAttachment(e){let t=this,n=this.parser,r=n.json.nodes[e],i=(r.extensions&&r.extensions[this.name]||{}).light;return i===void 0?null:this._loadLight(i).then(function(e){return n._getNodeRef(t.cache,i,e)})}},Zd=class{constructor(){this.name=Yd.KHR_MATERIALS_UNLIT}getMaterialType(){return $r}extendParams(e,t,n){let r=[];e.color=new W(1,1,1),e.opacity=1;let i=t.pbrMetallicRoughness;if(i){if(Array.isArray(i.baseColorFactor)){let t=i.baseColorFactor;e.color.setRGB(t[0],t[1],t[2],Ue),e.opacity=t[3]}i.baseColorTexture!==void 0&&r.push(n.assignTexture(e,`map`,i.baseColorTexture,He))}return Promise.all(r)}},Qd=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_EMISSIVE_STRENGTH}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);return n===null||n.emissiveStrength!==void 0&&(t.emissiveIntensity=n.emissiveStrength),Promise.resolve()}},$d=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_CLEARCOAT}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];if(n.clearcoatFactor!==void 0&&(t.clearcoat=n.clearcoatFactor),n.clearcoatTexture!==void 0&&r.push(this.parser.assignTexture(t,`clearcoatMap`,n.clearcoatTexture)),n.clearcoatRoughnessFactor!==void 0&&(t.clearcoatRoughness=n.clearcoatRoughnessFactor),n.clearcoatRoughnessTexture!==void 0&&r.push(this.parser.assignTexture(t,`clearcoatRoughnessMap`,n.clearcoatRoughnessTexture)),n.clearcoatNormalTexture!==void 0&&(r.push(this.parser.assignTexture(t,`clearcoatNormalMap`,n.clearcoatNormalTexture)),n.clearcoatNormalTexture.scale!==void 0)){let e=n.clearcoatNormalTexture.scale;t.clearcoatNormalScale=new B(e,e)}return Promise.all(r)}},ef=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_DIFFUSE_ROUGHNESS}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];return t.diffuseRoughness=n.diffuseRoughnessFactor===void 0?0:n.diffuseRoughnessFactor,n.diffuseRoughnessTexture!==void 0&&r.push(this.parser.assignTexture(t,`diffuseRoughnessMap`,n.diffuseRoughnessTexture)),Promise.all(r)}},tf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_DISPERSION}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);return n===null||(t.dispersion=n.dispersion===void 0?0:n.dispersion),Promise.resolve()}},nf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_IRIDESCENCE}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];return n.iridescenceFactor!==void 0&&(t.iridescence=n.iridescenceFactor),n.iridescenceTexture!==void 0&&r.push(this.parser.assignTexture(t,`iridescenceMap`,n.iridescenceTexture)),n.iridescenceIor!==void 0&&(t.iridescenceIOR=n.iridescenceIor),n.iridescenceThicknessMinimum!==void 0&&(t.iridescenceThicknessMinimum=n.iridescenceThicknessMinimum),n.iridescenceThicknessMaximum!==void 0&&(t.iridescenceThicknessMaximum=n.iridescenceThicknessMaximum),n.iridescenceThicknessTexture!==void 0&&r.push(this.parser.assignTexture(t,`iridescenceThicknessMap`,n.iridescenceThicknessTexture)),Promise.all(r)}},rf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_SHEEN}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];if(t.sheenColor=new W(0,0,0),t.sheenRoughness=0,t.sheen=1,n.sheenColorFactor!==void 0){let e=n.sheenColorFactor;t.sheenColor.setRGB(e[0],e[1],e[2],Ue)}return n.sheenRoughnessFactor!==void 0&&(t.sheenRoughness=n.sheenRoughnessFactor),n.sheenColorTexture!==void 0&&r.push(this.parser.assignTexture(t,`sheenColorMap`,n.sheenColorTexture,He)),n.sheenRoughnessTexture!==void 0&&r.push(this.parser.assignTexture(t,`sheenRoughnessMap`,n.sheenRoughnessTexture)),Promise.all(r)}},af=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_TRANSMISSION}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];return n.transmissionFactor!==void 0&&(t.transmission=n.transmissionFactor),n.transmissionTexture!==void 0&&r.push(this.parser.assignTexture(t,`transmissionMap`,n.transmissionTexture)),Promise.all(r)}},of=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_VOLUME}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];t.thickness=n.thicknessFactor===void 0?0:n.thicknessFactor,n.thicknessTexture!==void 0&&r.push(this.parser.assignTexture(t,`thicknessMap`,n.thicknessTexture)),t.attenuationDistance=n.attenuationDistance||1/0;let i=n.attenuationColor||[1,1,1];return t.attenuationColor=new W().setRGB(i[0],i[1],i[2],Ue),Promise.all(r)}},sf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_IOR}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);return n===null||(t.ior=n.ior===void 0?1.5:n.ior,t.ior===0&&(t.ior=1e3)),Promise.resolve()}},cf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_SPECULAR}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];t.specularIntensity=n.specularFactor===void 0?1:n.specularFactor,n.specularTexture!==void 0&&r.push(this.parser.assignTexture(t,`specularIntensityMap`,n.specularTexture));let i=n.specularColorFactor||[1,1,1];return t.specularColor=new W().setRGB(i[0],i[1],i[2],Ue),n.specularColorTexture!==void 0&&r.push(this.parser.assignTexture(t,`specularColorMap`,n.specularColorTexture,He)),Promise.all(r)}},lf=class{constructor(e){this.parser=e,this.name=Yd.EXT_MATERIALS_BUMP}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];return t.bumpScale=n.bumpFactor===void 0?1:n.bumpFactor,n.bumpTexture!==void 0&&r.push(this.parser.assignTexture(t,`bumpMap`,n.bumpTexture)),Promise.all(r)}},uf=class{constructor(e){this.parser=e,this.name=Yd.KHR_MATERIALS_ANISOTROPY}getMaterialType(e){return Jd(this.parser,e,this.name)===null?null:Qo}extendMaterialParams(e,t){let n=Jd(this.parser,e,this.name);if(n===null)return Promise.resolve();let r=[];return n.anisotropyStrength!==void 0&&(t.anisotropy=n.anisotropyStrength),n.anisotropyRotation!==void 0&&(t.anisotropyRotation=n.anisotropyRotation),n.anisotropyTexture!==void 0&&r.push(this.parser.assignTexture(t,`anisotropyMap`,n.anisotropyTexture)),Promise.all(r)}},df=class{constructor(e){this.parser=e,this.name=Yd.KHR_TEXTURE_BASISU}loadTexture(e){let t=this.parser,n=t.json,r=n.textures[e];if(!r.extensions||!r.extensions[this.name])return null;let i=r.extensions[this.name],a=t.options.ktx2Loader;if(!a){if(n.extensionsRequired&&n.extensionsRequired.indexOf(this.name)>=0)throw Error(`THREE.GLTFLoader: setKTX2Loader must be called before loading KTX2 textures`);return null}return t.loadTextureImage(e,i.source,a)}},ff=class{constructor(e){this.parser=e,this.name=Yd.EXT_TEXTURE_WEBP}loadTexture(e){let t=this.name,n=this.parser,r=n.json,i=r.textures[e];if(!i.extensions||!i.extensions[t])return null;let a=i.extensions[t],o=r.images[a.source],s=n.textureLoader;if(o.uri){let e=n.options.manager.getHandler(o.uri);e!==null&&(s=e)}return n.loadTextureImage(e,a.source,s)}},pf=class{constructor(e){this.parser=e,this.name=Yd.EXT_TEXTURE_AVIF}loadTexture(e){let t=this.name,n=this.parser,r=n.json,i=r.textures[e];if(!i.extensions||!i.extensions[t])return null;let a=i.extensions[t],o=r.images[a.source],s=n.textureLoader;if(o.uri){let e=n.options.manager.getHandler(o.uri);e!==null&&(s=e)}return n.loadTextureImage(e,a.source,s)}},mf=class{constructor(e,t){this.name=t,this.parser=e}loadBufferView(e){let t=this.parser.json,n=t.bufferViews[e];if(n.extensions&&n.extensions[this.name]){let e=n.extensions[this.name],r=this.parser.getDependency(`buffer`,e.buffer),i=this.parser.options.meshoptDecoder;if(!i||!i.supported){if(t.extensionsRequired&&t.extensionsRequired.indexOf(this.name)>=0)throw Error(`THREE.GLTFLoader: setMeshoptDecoder must be called before loading compressed files`);return null}return r.then(function(t){let n=e.byteOffset||0,r=e.byteLength||0,a=e.count,o=e.byteStride,s=new Uint8Array(t,n,r);return i.decodeGltfBufferAsync?i.decodeGltfBufferAsync(a,o,s,e.mode,e.filter).then(function(e){return e.buffer}):i.ready.then(function(){let t=new ArrayBuffer(a*o);return i.decodeGltfBuffer(new Uint8Array(t),a,o,s,e.mode,e.filter),t})})}return null}},hf=class{constructor(e){this.name=Yd.EXT_MESH_GPU_INSTANCING,this.parser=e}createNodeMesh(e){let t=this.parser.json,n=t.nodes[e];if(!n.extensions||!n.extensions[this.name]||n.mesh===void 0)return null;let r=t.meshes[n.mesh];for(let e of r.primitives)if(e.mode!==Ef.TRIANGLES&&e.mode!==Ef.TRIANGLE_STRIP&&e.mode!==Ef.TRIANGLE_FAN&&e.mode!==void 0)return null;let i=n.extensions[this.name].attributes,a=[],o={};for(let e in i)a.push(this.parser.getDependency(`accessor`,i[e]).then(t=>(o[e]=t,o[e])));return a.length<1?null:(a.push(this.parser.createNodeMesh(e)),Promise.all(a).then(e=>{let t=e.pop(),n=t.isGroup?t.children:[t],r=e[0].count,i=[];for(let e of n){let t=new H,n=new V,a=new Pt,s=new V(1,1,1),c=new Ii(e.geometry,e.material,r);for(let e=0;e<r;e++)o.TRANSLATION&&n.fromBufferAttribute(o.TRANSLATION,e),o.ROTATION&&a.fromBufferAttribute(o.ROTATION,e),o.SCALE&&s.fromBufferAttribute(o.SCALE,e),c.setMatrixAt(e,t.compose(n,a,s));let l=null;for(let e in o)if(e===`_COLOR_0`){let t=o[e];c.instanceColor=new Oi(t.array,t.itemSize,t.normalized)}else if(e!==`TRANSLATION`&&e!==`ROTATION`&&e!==`SCALE`){if(l===null){let e=c.geometry;l=new Lr,l.name=e.name;for(let t in e.attributes)l.setAttribute(t,e.attributes[t]);for(let t in e.morphAttributes)l.morphAttributes[t]=e.morphAttributes[t];e.index!==null&&l.setIndex(e.index),l.morphTargetsRelative=e.morphTargetsRelative;for(let t of e.groups)l.addGroup(t.start,t.count,t.materialIndex);e.boundingBox!==null&&(l.boundingBox=e.boundingBox.clone()),e.boundingSphere!==null&&(l.boundingSphere=e.boundingSphere.clone()),l.drawRange.start=e.drawRange.start,l.drawRange.count=e.drawRange.count,l.userData=Object.assign({},e.userData),c.geometry=l}let t=o[e];l.setAttribute(e,new Oi(t.array,t.itemSize,t.normalized))}jn.prototype.copy.call(c,e),this.parser.assignFinalMaterial(c),i.push(c)}return t.isGroup?(t.clear(),t.add(...i),t):i[0]}))}},gf=`glTF`,_f=12,vf={JSON:1313821514,BIN:5130562},yf=class{constructor(e){this.name=Yd.KHR_BINARY_GLTF,this.content=null,this.body=null;let t=new DataView(e,0,_f),n=new TextDecoder;if(this.header={magic:n.decode(new Uint8Array(e.slice(0,4))),version:t.getUint32(4,!0),length:t.getUint32(8,!0)},this.header.magic!==gf)throw Error(`THREE.GLTFLoader: Unsupported glTF-Binary header.`);if(this.header.version<2)throw Error(`THREE.GLTFLoader: Legacy binary file detected.`);let r=this.header.length-_f,i=new DataView(e,_f),a=0;for(;a<r;){let t=i.getUint32(a,!0);a+=4;let r=i.getUint32(a,!0);if(a+=4,r===vf.JSON){let r=new Uint8Array(e,_f+a,t);this.content=n.decode(r)}else if(r===vf.BIN){let n=_f+a;this.body=e.slice(n,n+t)}a+=t}if(this.content===null)throw Error(`THREE.GLTFLoader: JSON content not found.`)}},bf=class{constructor(e,t){if(!t)throw Error(`THREE.GLTFLoader: No DRACOLoader instance provided.`);this.name=Yd.KHR_DRACO_MESH_COMPRESSION,this.json=e,this.dracoLoader=t,this.dracoLoader.preload()}decodePrimitive(e,t){let n=this.json,r=this.dracoLoader,i=e.extensions[this.name].bufferView,a=e.extensions[this.name].attributes,o={},s={},c={};for(let e in a){let t=jf[e]||e.toLowerCase();o[t]=a[e]}for(let t in e.attributes){let r=jf[t]||t.toLowerCase();if(a[t]!==void 0){let i=n.accessors[e.attributes[t]];c[r]=Df[i.componentType].name,s[r]=i.normalized===!0}}return t.getDependency(`bufferView`,i).then(function(e){return new Promise(function(t,n){r.decodeDracoFile(e,function(e){for(let t in e.attributes){let n=e.attributes[t],r=s[t];r!==void 0&&(n.normalized=r)}t(e)},o,c,Ue,n)})})}},xf=class{constructor(){this.name=Yd.KHR_TEXTURE_TRANSFORM}extendTexture(e,t){if((t.texCoord===void 0||t.texCoord===e.channel)&&t.offset===void 0&&t.rotation===void 0&&t.scale===void 0)return e;if(e=e.clone(),t.texCoord!==void 0&&(e.channel=t.texCoord),t.offset!==void 0&&e.offset.fromArray(t.offset),t.rotation!==void 0&&(e.rotation=t.rotation),t.scale!==void 0&&e.repeat.fromArray(t.scale),t.rotation!==void 0){let t=Math.cos(e.rotation),n=Math.sin(e.rotation);e.matrix.set(e.repeat.x*t,e.repeat.y*n,e.offset.x,-e.repeat.x*n,e.repeat.y*t,e.offset.y,0,0,1),e.matrixAutoUpdate=!1}return e.needsUpdate=!0,e}},Sf=class{constructor(){this.name=Yd.KHR_MESH_QUANTIZATION}},Cf=class extends ss{constructor(e,t,n,r){super(e,t,n,r)}copySampleValue_(e){let t=this.resultBuffer,n=this.sampleValues,r=this.valueSize,i=e*r*3+r;for(let e=0;e!==r;e++)t[e]=n[i+e];return t}interpolate_(e,t,n,r){let i=this.resultBuffer,a=this.sampleValues,o=this.valueSize,s=o*2,c=o*3,l=r-t,u=(n-t)/l,d=u*u,f=d*u,p=e*c,m=p-c,h=-2*f+3*d,g=f-d,_=1-h,v=g-d+u;for(let e=0;e!==o;e++){let t=a[m+e+o],n=a[m+e+s]*l,r=a[p+e+o],c=a[p+e]*l;i[e]=_*t+v*n+h*r+g*c}return i}},wf=new Pt,Tf=class extends Cf{interpolate_(e,t,n,r){let i=super.interpolate_(e,t,n,r);return wf.fromArray(i).normalize().toArray(i),i}},Ef={FLOAT:5126,FLOAT_MAT3:35675,FLOAT_MAT4:35676,FLOAT_VEC2:35664,FLOAT_VEC3:35665,FLOAT_VEC4:35666,LINEAR:9729,REPEAT:10497,SAMPLER_2D:35678,POINTS:0,LINES:1,LINE_LOOP:2,LINE_STRIP:3,TRIANGLES:4,TRIANGLE_STRIP:5,TRIANGLE_FAN:6,UNSIGNED_BYTE:5121,UNSIGNED_SHORT:5123},Df={5120:Int8Array,5121:Uint8Array,5122:Int16Array,5123:Uint16Array,5125:Uint32Array,5126:Float32Array},Of={9728:i,9729:s,9984:a,9985:c,9986:o,9987:l},kf={33071:n,33648:r,10497:t},Af={SCALAR:1,VEC2:2,VEC3:3,VEC4:4,MAT2:4,MAT3:9,MAT4:16},jf={POSITION:`position`,NORMAL:`normal`,TANGENT:`tangent`,TEXCOORD_0:`uv`,TEXCOORD_1:`uv1`,TEXCOORD_2:`uv2`,TEXCOORD_3:`uv3`,COLOR_0:`color`,WEIGHTS_0:`skinWeight`,JOINTS_0:`skinIndex`},Mf={scale:`scale`,translation:`position`,rotation:`quaternion`,weights:`morphTargetInfluences`},Nf={CUBICSPLINE:void 0,LINEAR:P,STEP:Fe},Pf={OPAQUE:`OPAQUE`,MASK:`MASK`,BLEND:`BLEND`};function Ff(e){return e.DefaultMaterial===void 0&&(e.DefaultMaterial=new X({color:16777215,emissive:0,metalness:1,roughness:1,transparent:!1,depthTest:!0,side:0})),e.DefaultMaterial}function If(e,t,n){for(let r in n.extensions)e[r]===void 0&&(t.userData.gltfExtensions=t.userData.gltfExtensions||{},t.userData.gltfExtensions[r]=n.extensions[r])}function Lf(e,t){t.extras!==void 0&&(typeof t.extras==`object`?Object.assign(e.userData,t.extras):console.warn(`THREE.GLTFLoader: Ignoring primitive type .extras, `+t.extras))}function Rf(e,t,n){let r=!1,i=!1,a=!1;for(let e=0,n=t.length;e<n;e++){let n=t[e];if(n.POSITION!==void 0&&(r=!0),n.NORMAL!==void 0&&(i=!0),n.COLOR_0!==void 0&&(a=!0),r&&i&&a)break}if(!r&&!i&&!a)return Promise.resolve(e);let o=[],s=[],c=[];for(let l=0,u=t.length;l<u;l++){let u=t[l];if(r){let t=u.POSITION===void 0?e.attributes.position:n.getDependency(`accessor`,u.POSITION);o.push(t)}if(i){let t=u.NORMAL===void 0?e.attributes.normal:n.getDependency(`accessor`,u.NORMAL);s.push(t)}if(a){let t=u.COLOR_0===void 0?e.attributes.color:n.getDependency(`accessor`,u.COLOR_0);c.push(t)}}return Promise.all([Promise.all(o),Promise.all(s),Promise.all(c)]).then(function(t){let n=t[0],o=t[1],s=t[2];return r&&(e.morphAttributes.position=n),i&&(e.morphAttributes.normal=o),a&&(e.morphAttributes.color=s),e.morphTargetsRelative=!0,e})}function zf(e,t){if(e.updateMorphTargets(),t.weights!==void 0)for(let n=0,r=t.weights.length;n<r;n++)e.morphTargetInfluences[n]=t.weights[n];if(t.extras&&Array.isArray(t.extras.targetNames)){let n=t.extras.targetNames;if(e.morphTargetInfluences.length===n.length){e.morphTargetDictionary={};for(let t=0,r=n.length;t<r;t++)e.morphTargetDictionary[n[t]]=t}else console.warn(`THREE.GLTFLoader: Invalid extras.targetNames length. Ignoring names.`)}}function Bf(e){let t,n=e.extensions&&e.extensions[Yd.KHR_DRACO_MESH_COMPRESSION];if(t=n?`draco:`+n.bufferView+`:`+n.indices+`:`+Vf(n.attributes):e.indices+`:`+Vf(e.attributes)+`:`+e.mode,e.targets!==void 0)for(let n=0,r=e.targets.length;n<r;n++)t+=`:`+Vf(e.targets[n]);return t}function Vf(e){let t=``,n=Object.keys(e).sort();for(let r=0,i=n.length;r<i;r++)t+=n[r]+`:`+e[n[r]]+`;`;return t}function Hf(e){switch(e){case Int8Array:return 1/127;case Uint8Array:return 1/255;case Int16Array:return 1/32767;case Uint16Array:return 1/65535;default:throw Error(`THREE.GLTFLoader: Unsupported normalized accessor component type.`)}}function Uf(e){return e.search(/\.jpe?g($|\?)/i)>0||e.search(/^data\:image\/jpeg/)===0?`image/jpeg`:e.search(/\.webp($|\?)/i)>0||e.search(/^data\:image\/webp/)===0?`image/webp`:e.search(/\.ktx2($|\?)/i)>0||e.search(/^data\:image\/ktx2/)===0?`image/ktx2`:`image/png`}var Wf=new H,Gf=class{constructor(e={},t={}){this.json=e,this.extensions={},this.plugins={},this.options=t,this.cache=new qd,this.associations=new Map,this.primitiveCache={},this.nodeCache={},this.meshCache={refs:{},uses:{}},this.cameraCache={refs:{},uses:{}},this.lightCache={refs:{},uses:{}},this.sourceCache={},this.textureCache={},this.nodeNamesUsed={};let n=!1,r=-1,i=!1,a=-1;if(typeof navigator<`u`&&navigator.userAgent!==void 0){let e=navigator.userAgent;n=/^((?!chrome|android).)*safari/i.test(e)===!0;let t=e.match(/Version\/(\d+)/);r=n&&t?parseInt(t[1],10):-1,i=e.indexOf(`Firefox`)>-1,a=i?e.match(/Firefox\/([0-9]+)\./)[1]:-1}typeof createImageBitmap>`u`||n&&r<17||i&&a<98?(this.textureLoader=new Rs(this.options.manager),this.textureLoader.setPriority(this.options.priority),this.textureLoader.setCache(this.options.cache)):(this.textureLoader=new lc(this.options.manager),this.textureLoader.setPriority(this.options.priority),this.textureLoader.setCache(this.options.cache)),this.textureLoader.setCrossOrigin(this.options.crossOrigin),this.textureLoader.setWithCredentials(this.options.withCredentials),this.textureLoader.setRequestHeader(this.options.requestHeader),this.fileLoader=new Ps(this.options.manager),this.fileLoader.setPriority(this.options.priority),this.fileLoader.setCache(this.options.cache),this.fileLoader.setResponseType(`arraybuffer`),(this.options.withCredentials||this.options.crossOrigin===`use-credentials`)&&this.fileLoader.setWithCredentials(!0)}setExtensions(e){this.extensions=e}setPlugins(e){this.plugins=e}parse(e,t){let n=this,r=this.json,i=this.extensions;this.cache.removeAll(),this.nodeCache={},this._invokeAll(function(e){return e._markDefs&&e._markDefs()}),Promise.all(this._invokeAll(function(e){return e.beforeRoot&&e.beforeRoot()})).then(function(){return Promise.all([n.getDependencies(`scene`),n.getDependencies(`animation`),n.getDependencies(`camera`)])}).then(function(t){let a={scene:t[0][r.scene||0],scenes:t[0],animations:t[1],cameras:t[2],asset:r.asset,parser:n,userData:{}};return If(i,a,r),Lf(a,r),Promise.all(n._invokeAll(function(e){return e.afterRoot&&e.afterRoot(a)})).then(function(){for(let e of a.scenes)e.updateMatrixWorld();e(a)})}).catch(t)}_markDefs(){let e=this.json.nodes||[],t=this.json.skins||[],n=this.json.meshes||[];for(let n=0,r=t.length;n<r;n++){let r=t[n].joints;for(let t=0,n=r.length;t<n;t++)e[r[t]].isBone=!0}for(let t=0,r=e.length;t<r;t++){let r=e[t];r.mesh!==void 0&&(this._addNodeRef(this.meshCache,r.mesh),r.skin!==void 0&&(n[r.mesh].isSkinnedMesh=!0)),r.camera!==void 0&&this._addNodeRef(this.cameraCache,r.camera)}}_addNodeRef(e,t){t!==void 0&&(e.refs[t]===void 0&&(e.refs[t]=e.uses[t]=0),e.refs[t]++)}_getNodeRef(e,t,n){if(e.refs[t]<=1)return n;let r=n.clone(),i=(e,t)=>{let n=this.associations.get(e);n!=null&&this.associations.set(t,n);for(let[n,r]of e.children.entries())i(r,t.children[n])};return i(n,r),r.name+=`_instance_`+e.uses[t]++,r}_invokeOne(e){let t=Object.values(this.plugins);t.push(this);for(let n=0;n<t.length;n++){let r=e(t[n]);if(r)return r}return null}_invokeAll(e){let t=Object.values(this.plugins);t.unshift(this);let n=[];for(let r=0;r<t.length;r++){let i=e(t[r]);i&&n.push(i)}return n}getDependency(e,t){let n=e+`:`+t,r=this.cache.get(n);if(!r){switch(e){case`scene`:r=this.loadScene(t);break;case`node`:r=this._invokeOne(function(e){return e.loadNode&&e.loadNode(t)});break;case`mesh`:r=this._invokeOne(function(e){return e.loadMesh&&e.loadMesh(t)});break;case`accessor`:r=this.loadAccessor(t);break;case`bufferView`:r=this._invokeOne(function(e){return e.loadBufferView&&e.loadBufferView(t)});break;case`buffer`:r=this.loadBuffer(t);break;case`material`:r=this._invokeOne(function(e){return e.loadMaterial&&e.loadMaterial(t)});break;case`texture`:r=this._invokeOne(function(e){return e.loadTexture&&e.loadTexture(t)});break;case`skin`:r=this.loadSkin(t);break;case`animation`:r=this._invokeOne(function(e){return e.loadAnimation&&e.loadAnimation(t)});break;case`camera`:r=this.loadCamera(t);break;default:if(r=this._invokeOne(function(n){return n!=this&&n.getDependency&&n.getDependency(e,t)}),!r)throw Error(`Unknown type: `+e)}this.cache.add(n,r)}return r}getDependencies(e){let t=this.cache.get(e);if(!t){let n=this,r=this.json[e+(e===`mesh`?`es`:`s`)]||[];t=Promise.all(r.map(function(t,r){return n.getDependency(e,r)})),this.cache.add(e,t)}return t}loadBuffer(e){let t=this.json.buffers[e],n=this.fileLoader;if(t.type&&t.type!==`arraybuffer`)throw Error(`THREE.GLTFLoader: `+t.type+` buffer type is not supported.`);if(t.uri===void 0&&e===0)return Promise.resolve(this.extensions[Yd.KHR_BINARY_GLTF].body);let r=this.options;return new Promise(function(e,i){n.load(sc.resolveURL(t.uri,r.path),e,void 0,function(){i(Error(`THREE.GLTFLoader: Failed to load buffer "`+t.uri+`".`))})})}loadBufferView(e){let t=this.json.bufferViews[e];return this.getDependency(`buffer`,t.buffer).then(function(e){let n=t.byteLength||0,r=t.byteOffset||0;return e.slice(r,r+n)})}loadAccessor(e){let t=this,n=this.json,r=this.json.accessors[e];if(r.bufferView===void 0&&r.sparse===void 0){let e=Af[r.type],t=Df[r.componentType],n=r.normalized===!0,i=new t(r.count*e);return Promise.resolve(new G(i,e,n))}let i=[];return r.bufferView===void 0?i.push(null):i.push(this.getDependency(`bufferView`,r.bufferView)),r.sparse!==void 0&&(i.push(this.getDependency(`bufferView`,r.sparse.indices.bufferView)),i.push(this.getDependency(`bufferView`,r.sparse.values.bufferView))),Promise.all(i).then(function(e){let i=e[0],a=Af[r.type],o=Df[r.componentType],s=o.BYTES_PER_ELEMENT,c=s*a,l=r.byteOffset||0,u=r.bufferView===void 0?void 0:n.bufferViews[r.bufferView].byteStride,d=r.normalized===!0,f,p;if(u&&u!==c){let e=Math.floor(l/u),n=`InterleavedBuffer:`+r.bufferView+`:`+r.componentType+`:`+e+`:`+r.count,c=t.cache.get(n);c||(f=new o(i,e*u,r.count*u/s),c=new Rr(f,u/s),t.cache.add(n,c)),p=new Vr(c,a,l%u/s,d)}else f=i===null?new o(r.count*a):new o(i,l,r.count*a),p=new G(f,a,d);if(r.sparse!==void 0){let t=Af.SCALAR,n=Df[r.sparse.indices.componentType],s=r.sparse.indices.byteOffset||0,c=r.sparse.values.byteOffset||0,l=new n(e[1],s,r.sparse.count*t),u=new o(e[2],c,r.sparse.count*a);i!==null&&(p=new G(p.array.slice(),p.itemSize,p.normalized)),p.normalized=!1;for(let e=0,t=l.length;e<t;e++){let t=l[e];if(p.setX(t,u[e*a]),a>=2&&p.setY(t,u[e*a+1]),a>=3&&p.setZ(t,u[e*a+2]),a>=4&&p.setW(t,u[e*a+3]),a>=5)throw Error(`THREE.GLTFLoader: Unsupported itemSize in sparse BufferAttribute.`)}p.normalized=d}return p})}loadTexture(e){let t=this.json,n=this.options,r=t.textures[e].source,i=t.images[r],a=this.textureLoader;if(i.uri){let e=n.manager.getHandler(i.uri);e!==null&&(a=e)}return this.loadTextureImage(e,r,a)}loadTextureImage(e,t,n){let r=this,i=this.json,a=i.textures[e],o=i.images[t],s=(o.uri||o.bufferView)+`:`+a.sampler;if(this.textureCache[s])return this.textureCache[s];let c=this.loadImageSource(t,n).then(function(t){t.flipY=!1,t.name=a.name||o.name||``,t.name===``&&typeof o.uri==`string`&&o.uri.startsWith(`data:image/`)===!1&&(t.name=o.uri);let n=(i.samplers||{})[a.sampler]||{};return t.magFilter=Of[n.magFilter]||1006,t.minFilter=Of[n.minFilter]||1008,t.wrapS=kf[n.wrapS]||1e3,t.wrapT=kf[n.wrapT]||1e3,t.generateMipmaps=!t.isCompressedTexture&&t.minFilter!==1003&&t.minFilter!==1006,r.associations.set(t,{textures:e}),t}).catch(function(){return null});return this.textureCache[s]=c,c}loadImageSource(e,t){let n=this,r=this.json,i=this.options;if(this.sourceCache[e]!==void 0)return this.sourceCache[e].then(e=>e.clone());let a=r.images[e],o=self.URL||self.webkitURL,s=a.uri||``,c=!1,l;if(t.isKTX2Loader===!0&&a.bufferView!==void 0)l=n.getDependency(`bufferView`,a.bufferView).then(function(e){return new Promise(function(n,r){t.parse(e,n,r)})});else{if(a.bufferView!==void 0)s=n.getDependency(`bufferView`,a.bufferView).then(function(e){c=!0;let t=new Blob([e],{type:a.mimeType});return s=o.createObjectURL(t),s});else if(a.uri===void 0)throw Error(`THREE.GLTFLoader: Image `+e+` is missing URI and bufferView`);l=Promise.resolve(s).then(function(e){return new Promise(function(n,r){let a=n;t.isImageBitmapLoader===!0&&(a=function(e){let t=new Qt(e);t.needsUpdate=!0,n(t)}),t.load(sc.resolveURL(e,i.path),a,void 0,r)})})}let u=l.then(function(e){return c===!0&&o.revokeObjectURL(s),Lf(e,a),e.userData.mimeType=a.mimeType||Uf(a.uri),e}).catch(function(e){throw console.error(`THREE.GLTFLoader: Couldn't load texture`,s),e});return this.sourceCache[e]=u,u}assignTexture(e,t,n,r){let i=this;return this.getDependency(`texture`,n.index).then(function(a){if(!a)return null;if(n.texCoord!==void 0&&n.texCoord>0&&(a=a.clone(),a.channel=n.texCoord),i.extensions[Yd.KHR_TEXTURE_TRANSFORM]){let e=n.extensions===void 0?void 0:n.extensions[Yd.KHR_TEXTURE_TRANSFORM];if(e){let t=i.associations.get(a);a=i.extensions[Yd.KHR_TEXTURE_TRANSFORM].extendTexture(a,e),i.associations.set(a,t)}}return r!==void 0&&(a.colorSpace=r),e[t]=a,a})}assignFinalMaterial(e){let t=e.geometry,n=e.material,r=t.attributes.tangent===void 0,i=t.attributes.color!==void 0,a=t.attributes.normal===void 0;if(e.isPoints){let e=`PointsMaterial:`+n.uuid,t=this.cache.get(e);t||(t=new ra,qr.prototype.copy.call(t,n),t.color.copy(n.color),t.map=n.map,t.sizeAttenuation=!1,this.cache.add(e,t)),n=t}else if(e.isLine){let e=`LineBasicMaterial:`+n.uuid,t=this.cache.get(e);t||(t=new Ui,qr.prototype.copy.call(t,n),t.color.copy(n.color),t.map=n.map,this.cache.add(e,t)),n=t}if(r||i||a){let e=`ClonedMaterial:`+n.uuid+`:`;r&&(e+=`derivative-tangents:`),i&&(e+=`vertex-colors:`),a&&(e+=`flat-shading:`);let t=this.cache.get(e);t||(t=n.clone(),i&&(t.vertexColors=!0),a&&(t.flatShading=!0),r&&(t.normalScale&&(t.normalScale.y*=-1),t.clearcoatNormalScale&&(t.clearcoatNormalScale.y*=-1)),this.cache.add(e,t),this.associations.set(t,this.associations.get(n))),n=t}e.material=n}getMaterialType(){return X}loadMaterial(e){let t=this,n=this.json,r=this.extensions,i=n.materials[e],a,o={},s=i.extensions||{},c=[];if(s[Yd.KHR_MATERIALS_UNLIT]){let e=r[Yd.KHR_MATERIALS_UNLIT];a=e.getMaterialType(),c.push(e.extendParams(o,i,t))}else{let n=i.pbrMetallicRoughness||{};if(o.color=new W(1,1,1),o.opacity=1,Array.isArray(n.baseColorFactor)){let e=n.baseColorFactor;o.color.setRGB(e[0],e[1],e[2],Ue),o.opacity=e[3]}n.baseColorTexture!==void 0&&c.push(t.assignTexture(o,`map`,n.baseColorTexture,He)),o.metalness=n.metallicFactor===void 0?1:n.metallicFactor,o.roughness=n.roughnessFactor===void 0?1:n.roughnessFactor,n.metallicRoughnessTexture!==void 0&&(c.push(t.assignTexture(o,`metalnessMap`,n.metallicRoughnessTexture)),c.push(t.assignTexture(o,`roughnessMap`,n.metallicRoughnessTexture))),a=this._invokeOne(function(t){return t.getMaterialType&&t.getMaterialType(e)}),c.push(Promise.all(this._invokeAll(function(t){return t.extendMaterialParams&&t.extendMaterialParams(e,o)})))}i.doubleSided===!0&&(o.side=2);let l=i.alphaMode||Pf.OPAQUE;if(l===Pf.BLEND?(o.transparent=!0,o.depthWrite=!1):(o.transparent=!1,l===Pf.MASK&&(o.alphaTest=i.alphaCutoff===void 0?.5:i.alphaCutoff)),i.normalTexture!==void 0&&a!==$r&&(c.push(t.assignTexture(o,`normalMap`,i.normalTexture)),o.normalScale=new B(1,1),i.normalTexture.scale!==void 0)){let e=i.normalTexture.scale;o.normalScale.set(e,e)}if(i.occlusionTexture!==void 0&&a!==$r&&(c.push(t.assignTexture(o,`aoMap`,i.occlusionTexture)),i.occlusionTexture.strength!==void 0&&(o.aoMapIntensity=i.occlusionTexture.strength)),i.emissiveFactor!==void 0&&a!==$r){let e=i.emissiveFactor;o.emissive=new W().setRGB(e[0],e[1],e[2],Ue)}return i.emissiveTexture!==void 0&&a!==$r&&c.push(t.assignTexture(o,`emissiveMap`,i.emissiveTexture,He)),Promise.all(c).then(function(){let n=new a(o);return i.name&&(n.name=i.name),Lf(n,i),t.associations.set(n,{materials:e}),i.extensions&&If(r,n,i),n})}createUniqueName(e){let t=Tc.sanitizeNodeName(e||``);return t in this.nodeNamesUsed?t+`_`+ ++this.nodeNamesUsed[t]:(this.nodeNamesUsed[t]=0,t)}loadGeometries(e){let t=this,n=this.extensions,r=this.primitiveCache;function i(e){return n[Yd.KHR_DRACO_MESH_COMPRESSION].decodePrimitive(e,t).then(function(n){return qf(n,e,t)})}let a=[];for(let n=0,o=e.length;n<o;n++){let o=e[n],s=Bf(o),c=r[s];if(c)a.push(c.promise);else{let e;e=o.extensions&&o.extensions[Yd.KHR_DRACO_MESH_COMPRESSION]?i(o):qf(new Lr,o,t),o.mode===Ef.TRIANGLE_STRIP?e=e.then(e=>Hd(e,1)):o.mode===Ef.TRIANGLE_FAN&&(e=e.then(e=>Hd(e,2))),r[s]={primitive:o,promise:e},a.push(e)}}return Promise.all(a)}loadMesh(e){let t=this,n=this.json,r=this.extensions,i=n.meshes[e],a=i.primitives,o=[];for(let e=0,t=a.length;e<t;e++){let t=a[e].material===void 0?Ff(this.cache):this.getDependency(`material`,a[e].material);o.push(t)}return o.push(t.loadGeometries(a)),Promise.all(o).then(async function(n){let o=n.slice(0,n.length-1),s=n[n.length-1],c=[];for(let n=0,l=s.length;n<l;n++){let l=s[n],u=a[n],d,f=o[n];if(u.mode===Ef.TRIANGLES||u.mode===Ef.TRIANGLE_STRIP||u.mode===Ef.TRIANGLE_FAN||u.mode===void 0){let e=i.isSkinnedMesh===!0,t=l.hasAttribute(`skinIndex`)&&l.hasAttribute(`skinWeight`);e&&t===!1&&console.warn(`THREE.GLTFLoader: Missing skinIndex or skinWeight attributes. Skinning disabled.`),d=e&&t?new Si(l,f):new q(l,f),d.isSkinnedMesh===!0&&d.normalizeSkinWeights()}else if(u.mode===Ef.LINES)d=new ta(l,f);else if(u.mode===Ef.LINE_STRIP)d=new Zi(l,f);else if(u.mode===Ef.LINE_LOOP)d=new na(l,f);else if(u.mode===Ef.POINTS)d=new ca(l,f);else throw Error(`THREE.GLTFLoader: Primitive mode unsupported: `+u.mode);Object.keys(d.geometry.morphAttributes).length>0&&zf(d,i),d.name=t.createUniqueName(i.name||`mesh_`+e),Lf(d,i),u.extensions&&If(r,d,u),t.assignFinalMaterial(d),c.push(d)}for(let n=0,r=c.length;n<r;n++)t.associations.set(c[n],{meshes:e,primitives:n});if(c.length===1)return i.extensions&&If(r,c[0],i),c[0];let l=new U;i.extensions&&If(r,l,i),t.associations.set(l,{meshes:e});for(let e=0,t=c.length;e<t;e++)l.add(c[e]);return l})}loadCamera(e){let t,n=this.json.cameras[e],r=n[n.type];if(!r)console.warn(`THREE.GLTFLoader: Missing camera parameters.`);else return n.type===`perspective`?t=new Qs(Nt.radToDeg(r.yfov),r.aspectRatio||1,r.znear||1,r.zfar||2e6):n.type===`orthographic`&&(t=new rc(-r.xmag,r.xmag,r.ymag,-r.ymag,r.znear,r.zfar)),n.name&&(t.name=this.createUniqueName(n.name)),Lf(t,n),Promise.resolve(t)}loadSkin(e){let t=this.json.skins[e],n=[];for(let e=0,r=t.joints.length;e<r;e++)n.push(this._loadNodeShallow(t.joints[e]));return t.inverseBindMatrices===void 0?n.push(null):n.push(this.getDependency(`accessor`,t.inverseBindMatrices)),Promise.all(n).then(function(e){let n=e.pop(),r=e,i=[],a=[];for(let e=0,o=r.length;e<o;e++){let o=r[e];if(o){i.push(o);let t=new H;n!==null&&t.fromArray(n.array,e*16),a.push(t)}else console.warn(`THREE.GLTFLoader: Joint "%s" could not be found.`,t.joints[e])}return new Di(i,a)})}loadAnimation(e){let t=this.json,n=this,r=t.animations[e],i=r.name?r.name:`animation_`+e,a=[],o=[],s=[],c=[],l=[];for(let e=0,t=r.channels.length;e<t;e++){let t=r.channels[e],n=r.samplers[t.sampler],i=t.target,u=i.node,d=r.parameters===void 0?n.input:r.parameters[n.input],f=r.parameters===void 0?n.output:r.parameters[n.output];i.node!==void 0&&(a.push(this.getDependency(`node`,u)),o.push(this.getDependency(`accessor`,d)),s.push(this.getDependency(`accessor`,f)),c.push(n),l.push(i))}return Promise.all([Promise.all(a),Promise.all(o),Promise.all(s),Promise.all(c),Promise.all(l)]).then(function(e){let t=e[0],a=e[1],o=e[2],s=e[3],c=e[4],l=[];for(let e=0,r=t.length;e<r;e++){let r=t[e],i=a[e],u=o[e],d=s[e],f=c[e];if(r===void 0)continue;r.updateMatrix&&r.updateMatrix();let p=n._createAnimationTracks(r,i,u,d,f);if(p)for(let e=0;e<p.length;e++)l.push(p[e])}let u=new Ts(i,void 0,l);return Lf(u,r),u})}createNodeMesh(e){let t=this.json,n=this,r=t.nodes[e];return r.mesh===void 0?null:n.getDependency(`mesh`,r.mesh).then(function(e){let t=n._getNodeRef(n.meshCache,r.mesh,e);return r.weights!==void 0&&t.traverse(function(e){if(e.isMesh)for(let t=0,n=r.weights.length;t<n;t++)e.morphTargetInfluences[t]=r.weights[t]}),t})}loadNode(e){let t=this.json,n=this,r=t.nodes[e],i=n._loadNodeShallow(e),a=[],o=r.children||[];for(let e=0,t=o.length;e<t;e++)a.push(n.getDependency(`node`,o[e]));let s=r.skin===void 0?Promise.resolve(null):n.getDependency(`skin`,r.skin);return Promise.all([i,Promise.all(a),s]).then(function(e){let t=e[0],n=e[1],r=e[2];r!==null&&t.traverse(function(e){e.isSkinnedMesh&&e.bind(r,Wf)});for(let e=0,r=n.length;e<r;e++)t.add(n[e]);if(t.userData.pivot!==void 0&&n.length>0){let e=t.userData.pivot,r=n[0];t.pivot=new V().fromArray(e),t.position.x-=e[0],t.position.y-=e[1],t.position.z-=e[2],r.position.set(0,0,0),delete t.userData.pivot}return t})}_loadNodeShallow(e){let t=this.json,n=this.extensions,r=this;if(this.nodeCache[e]!==void 0)return this.nodeCache[e];let i=t.nodes[e],a=i.name?r.createUniqueName(i.name):``,o=[],s=r._invokeOne(function(t){return t.createNodeMesh&&t.createNodeMesh(e)});return s&&o.push(s),i.camera!==void 0&&o.push(r.getDependency(`camera`,i.camera).then(function(e){return r._getNodeRef(r.cameraCache,i.camera,e)})),r._invokeAll(function(t){return t.createNodeAttachment&&t.createNodeAttachment(e)}).forEach(function(e){o.push(e)}),this.nodeCache[e]=Promise.all(o).then(function(t){let o;if(o=i.isBone===!0?new Ci:t.length>1?new U:t.length===1?t[0]:new jn,o!==t[0])for(let e=0,n=t.length;e<n;e++)o.add(t[e]);if(i.name&&(o.userData.name=i.name,o.name=a),Lf(o,i),i.extensions&&If(n,o,i),i.matrix!==void 0){let e=new H;e.fromArray(i.matrix),o.applyMatrix4(e)}else i.translation!==void 0&&o.position.fromArray(i.translation),i.rotation!==void 0&&o.quaternion.fromArray(i.rotation),i.scale!==void 0&&o.scale.fromArray(i.scale);if(!r.associations.has(o))r.associations.set(o,{});else if(i.mesh!==void 0&&r.meshCache.refs[i.mesh]>1){let e=r.associations.get(o);r.associations.set(o,{...e})}return r.associations.get(o).nodes=e,o}),this.nodeCache[e]}loadScene(e){let t=this.extensions,n=this.json.scenes[e],r=this,i=new U;n.name&&(i.name=r.createUniqueName(n.name)),Lf(i,n),n.extensions&&If(t,i,n);let a=n.nodes||[],o=[];for(let e=0,t=a.length;e<t;e++)o.push(r.getDependency(`node`,a[e]));return Promise.all(o).then(function(e){for(let t=0,n=e.length;t<n;t++){let n=e[t];n.parent===null?i.add(n):i.add(Wd(n))}return r.associations=(e=>{let t=new Map;for(let[e,n]of r.associations)(e instanceof qr||e instanceof Qt)&&t.set(e,n);return e.traverse(e=>{let n=r.associations.get(e);n!=null&&t.set(e,n)}),t})(i),i})}_createAnimationTracks(e,t,n,r,i){let a=[],o=e.name?e.name:e.uuid,s=[];function c(e){e.morphTargetInfluences&&s.push(e.name?e.name:e.uuid)}Mf[i.path]===Mf.weights?(c(e),e.isGroup&&e.children.forEach(c)):s.push(o);let l;switch(Mf[i.path]){case Mf.weights:l=bs;break;case Mf.rotation:l=Ss;break;case Mf.translation:case Mf.scale:l=ws;break;default:switch(n.itemSize){case 1:l=bs;break;default:l=ws}}let u=r.interpolation===void 0?P:Nf[r.interpolation],d=this._getArrayFromAccessor(n);for(let e=0,n=s.length;e<n;e++){let n=new l(s[e]+`.`+Mf[i.path],t.array,d,u);r.interpolation===`CUBICSPLINE`&&this._createCubicSplineTrackInterpolant(n),a.push(n)}return a}_getArrayFromAccessor(e){let t=e.array;if(e.normalized){let e=Hf(t.constructor),n=new Float32Array(t.length);for(let r=0,i=t.length;r<i;r++)n[r]=t[r]*e;t=n}return t}_createCubicSplineTrackInterpolant(e){e.createInterpolant=function(e){return new(this instanceof Ss?Tf:Cf)(this.times,this.values,this.getValueSize()/3,e)},e.createInterpolant.isInterpolantFactoryMethodGLTFCubicSpline=!0}};function Kf(e,t,n){let r=t.attributes,i=new tr;if(r.POSITION!==void 0){let e=n.json.accessors[r.POSITION],t=e.min,a=e.max;if(t!==void 0&&a!==void 0){if(i.set(new V(t[0],t[1],t[2]),new V(a[0],a[1],a[2])),e.normalized){let t=Hf(Df[e.componentType]);i.min.multiplyScalar(t),i.max.multiplyScalar(t)}}else{console.warn(`THREE.GLTFLoader: Missing min/max properties for accessor POSITION.`);return}}else return;let a=t.targets;if(a!==void 0){let e=new V,t=new V;for(let r=0,i=a.length;r<i;r++){let i=a[r];if(i.POSITION!==void 0){let r=n.json.accessors[i.POSITION],a=r.min,o=r.max;if(a!==void 0&&o!==void 0){if(t.setX(Math.max(Math.abs(a[0]),Math.abs(o[0]))),t.setY(Math.max(Math.abs(a[1]),Math.abs(o[1]))),t.setZ(Math.max(Math.abs(a[2]),Math.abs(o[2]))),r.normalized){let e=Hf(Df[r.componentType]);t.multiplyScalar(e)}e.max(t)}else console.warn(`THREE.GLTFLoader: Missing min/max properties for accessor POSITION.`)}}i.expandByVector(e)}e.boundingBox=i;let o=new kr;i.getCenter(o.center),o.radius=i.min.distanceTo(i.max)/2,e.boundingSphere=o}function qf(e,t,n){let r=t.attributes,i=[];function a(t,r){return n.getDependency(`accessor`,t).then(function(t){e.setAttribute(r,t)})}for(let t in r){let n=jf[t]||t.toLowerCase();n in e.attributes||i.push(a(r[t],n))}if(t.indices!==void 0&&!e.index){let r=n.getDependency(`accessor`,t.indices).then(function(t){e.setIndex(t)});i.push(r)}return Ht.workingColorSpace!==`srgb-linear`&&`COLOR_0`in r&&console.warn(`THREE.GLTFLoader: Converting vertex colors from "srgb-linear" to "${Ht.workingColorSpace}" not supported.`),Lf(e,t),Kf(e,t,n),Promise.all(i).then(function(){return t.targets===void 0?e:Rf(e,t.targets,n)})}var Jf=[{id:`jepa`,name:`JEPA lookahead`,note:`True gravity. Reads the ground ahead. A bad forecast makes it ease off.`,paint:9072466,earthBelief:!1,knowsGround:!0,usesSurprise:!0,margin:.64,vMax:34,lookBase:14,lookGain:2.3,apex:0},{id:`vla`,name:`Tiny VLA`,note:`32×18 onboard camera and the instruction line. A small conv net trained on this course, not a published model.`,paint:2900560,earthBelief:!1,knowsGround:!0,usesSurprise:!1,margin:.72,vMax:32,lookBase:8,lookGain:.75,apex:.04},{id:`safety`,name:`Safety gate`,note:`Same look-ahead as JEPA, but surprise and any hole are allowed to veto speed.`,paint:14867924,earthBelief:!1,knowsGround:!0,usesSurprise:!0,margin:.4,vMax:15,lookBase:12,lookGain:2,apex:0},{id:`apex`,name:`Late apex`,note:`Inside line, late brake. It does not look for holes. It finds them.`,paint:1776928,earthBelief:!0,knowsGround:!1,usesSurprise:!1,margin:.92,vMax:42,lookBase:7,lookGain:1.05,apex:.34},{id:`djepa`,name:`Drive-JEPA`,note:`Perception-free. One front camera, ViT-L, 307M. Waits for a GPU Bot trace. It does not look at the heightfield.`,paint:9059108,earthBelief:!1,knowsGround:!1,usesSurprise:!1,margin:.7,vMax:16,lookBase:8,lookGain:.4,apex:0},{id:`ipad`,name:`iPad`,note:`Proposal scorer. ResNet-34, camera only. Waits for a GPU Bot trace.`,paint:12887412,earthBelief:!1,knowsGround:!1,usesSurprise:!1,margin:.7,vMax:16,lookBase:8,lookGain:.4,apex:0},{id:`sgdrive`,name:`SGDrive`,note:`2B vision-language model plus a small decoder. Waits for a GPU Bot trace. Its weights may not be public yet.`,paint:7240838,earthBelief:!1,knowsGround:!1,usesSurprise:!1,margin:.7,vMax:16,lookBase:8,lookGain:.4,apex:0}],Yf=28;function Xf(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function Zf(e,t){let n=Math.imul(e,374761393)+Math.imul(t,668265263);return n=(n^n>>>13)>>>0,n=Math.imul(n,1274126177),((n^n>>>16)>>>0)/4294967296}function Qf(e,t){let n=Math.floor(e),r=Math.floor(t),i=e-n,a=t-r,o=i*i*(3-2*i),s=a*a*(3-2*a),c=Zf(n,r),l=Zf(n+1,r),u=Zf(n,r+1),d=Zf(n+1,r+1);return c+(l-c)*o+(u-c)*s+(c-l-u+d)*o*s}function $f(e,t){let n=0,r=.5,i=1;for(let a=0;a<5;a++)n+=r*Qf(e*i,t*i),r*=.5,i*=2;return n}function ep(e,t){let n=t*Math.PI*2;return e===`hellas`?{x:170*Math.cos(n)+14*Math.cos(2*n),z:120*Math.sin(n)+8*Math.sin(3*n)}:e===`underwood`?{x:145*Math.cos(n)+16*Math.cos(2*n+.4),z:95*Math.sin(n)+8*Math.sin(3*n)}:e===`moon`?{x:150*Math.cos(n)+18*Math.cos(2*n+.6),z:105*Math.sin(n)+10*Math.sin(3*n)}:e===`europa`?{x:160*Math.cos(n)+14*Math.sin(2*n+.3),z:100*Math.sin(n)+9*Math.cos(3*n+.5)}:e===`titan`?{x:155*Math.cos(n)+15*Math.cos(2*n-.5),z:102*Math.sin(n)+11*Math.sin(3*n+.4)}:e===`hillclimb`?{x:165*Math.cos(n)+12*Math.cos(2*n),z:100*Math.sin(n)+6*Math.sin(3*n)}:e===`venus`?{x:148*Math.cos(n)+12*Math.sin(2*n+.8),z:108*Math.sin(n)+8*Math.cos(3*n-.3)}:rp(t)}var tp=[[`S`,310.3],[`A`,26,85,1],[`S`,168.31],[`A`,60,30,-1],[`S`,99.9],[`A`,38,70,1],[`S`,107.3],[`A`,16,165,1],[`S`,62.4],[`A`,45,60,-1],[`S`,62],[`A`,22,40,1],[`S`,7],[`A`,22,40,-1],[`S`,78],[`A`,30,50,-1],[`A`,30,55,1],[`A`,30,50,-1],[`S`,117.988],[`A`,75,55,1],[`S`,45.8],[`A`,32,70,1],[`S`,6.9],[`A`,24,50,1]],np=(()=>{let e=0,t=0,n=0,r=0;return{segs:tp.map(i=>{let a=i[0]===`S`?i[1]:i[1]*i[2]*Math.PI/180,o={sg:i,x:e,z:t,h:n,s0:r,len:a};if(i[0]===`S`)e+=Math.cos(n)*a,t+=Math.sin(n)*a;else{i[1];let r=i[2]*Math.PI/180,s=i[3],c=Math.max(2,Math.round(a/.05));for(let i=0;i<c;i++){let i=s*r/c,o=n+i/2;e+=Math.cos(o)*a/c,t+=Math.sin(o)*a/c,n+=i}n=o.h+s*r}return r+=a,o}),total:r}})();function rp(e){let t=e*np.total,n=np.segs,r=n.length-1;for(let e=0;e<n.length;e++)if(t<n[e].s0+n[e].len){r=e;break}let i=n[r],a=t-i.s0;if(i.sg[0]===`S`)return{x:i.x+Math.cos(i.h)*a,z:i.z+Math.sin(i.h)*a};let o=i.sg[1],s=i.sg[3],c=i.h+s*a/o;return{x:i.x+o/s*(Math.sin(c)-Math.sin(i.h)),z:i.z-o/s*(Math.cos(c)-Math.cos(i.h))}}function ip(e){let t=2400,n=[];for(let r=0;r<t;r++)n.push(ep(e,r/t));let r=new Float64Array(2401);for(let e=1;e<=t;e++){let i=n[e-1],a=n[e%t];r[e]=r[e-1]+Math.hypot(a.x-i.x,a.z-i.z)}let i=r[t],a=[];for(let e=0;e<i-1;e+=2){let i=0,o=2399;for(;i<o;){let t=i+o>>1;r[t+1]<e?i=t+1:o=t}let s=r[i],c=r[i+1],l=c>s?(e-s)/(c-s):0,u=n[i],d=n[(i+1)%t];a.push({x:u.x+(d.x-u.x)*l,z:u.z+(d.z-u.z)*l,s:e})}return a}function ap(e){let t=new Map;for(let n=0;n<e.length;n++){let r=e[n],i=Math.floor(r.x/Yf)*8192+Math.floor(r.z/Yf),a=t.get(i);a?a.push(n):t.set(i,[n])}return t}var op={hellas:{id:`hellas`,name:`Hellas Basin`,place:`Mars`,g:3.71,muRoad:.72,muOff:.3,halfWidth:7.4,shoulder:5,horizon:`#d7a484`,zenith:`#e6cbb6`,sun:[.62,.58,.2],sunColor:`#ffd0aa`,fog:.0012,exposure:1.02,berm:!0,curbs:!1,trees:!1,wall:null,grade:8,detail:1.15,road:[.62,.26,.14],soilA:[.68,.28,.14],soilB:[.84,.4,.2]},underwood:{id:`underwood`,name:`Underwood`,place:`Forest`,g:9.81,muRoad:.58,muOff:.32,halfWidth:4.5,shoulder:2.4,horizon:`#d4ddd2`,zenith:`#7d94aa`,sun:[.35,.55,.22],sunColor:`#fff4e4`,fog:.01,exposure:1.05,berm:!1,curbs:!1,trees:!0,wall:1.4,grade:9,detail:1.6,road:[.24,.22,.19],soilA:[.14,.18,.12],soilB:[.22,.26,.16]},circuit:{id:`circuit`,name:`Club Circuit`,place:`Asphalt`,g:9.81,muRoad:1.02,muOff:.4,halfWidth:6,shoulder:3.2,horizon:`#f0d2b4`,zenith:`#6d8eb8`,sun:[.78,.42,.12],sunColor:`#ffe1c2`,fog:.0036,exposure:1.15,berm:!1,curbs:!0,trees:!1,wall:.35,grade:2.2,detail:.4,road:[.17,.18,.2],soilA:[.22,.26,.18],soilB:[.34,.32,.26]},moon:{id:`moon`,name:`Mare Undarum`,place:`Moon`,g:1.62,muRoad:.55,muOff:.45,halfWidth:3.5,shoulder:2.5,horizon:`#000000`,zenith:`#000000`,sun:[.9122,.4067,.0499],sunColor:`#fffcf8`,fog:0,exposure:1,berm:!1,curbs:!1,trees:!1,wall:null,grade:3,detail:.35,road:[.1,.095,.088],soilA:[.115,.109,.1],soilB:[.13,.123,.112],vehicle:{airDrag:0,rolling:.05,aFloor:0,offC0:.06,offC1:.01,vTop:4.2,wheelbase:2.29,track:1.83},sky:{name:`Earth`,dir:[-.9332,.3566,.0443],diameterDeg:1.9,albedo:.3}},europa:{id:`europa`,name:`Ridged plains`,place:`Europa`,g:1.315,muRoad:.35,muOff:.3,halfWidth:4,shoulder:3,horizon:`#000000`,zenith:`#000000`,sun:[.8632,.5,.0703],sunColor:`#fffcf8`,fog:0,exposure:1,berm:!1,curbs:!1,trees:!1,wall:null,grade:4,detail:.5,road:[.6,.6,.6],soilA:[.66,.65,.64],soilB:[.5,.41,.34],vehicle:{airDrag:0,rolling:.026,aFloor:0,offC0:.03,offC1:.01,vTop:3.4},sky:{name:`Jupiter`,dir:[-.9665,.2541,.036],diameterDeg:12.17,albedo:.52}},titan:{id:`titan`,name:`Belet Interdune`,place:`Titan`,g:1.352,muRoad:.42,muOff:.32,halfWidth:4,shoulder:3,horizon:`#965722`,zenith:`#b57230`,sun:[.25,.94,.22],sunColor:`#e8a85c`,fog:.0145,exposure:1,berm:!1,curbs:!1,trees:!1,wall:null,grade:3.2,detail:.45,road:[.11,.08,.05],soilA:[.13,.095,.06],soilB:[.18,.14,.095],vehicle:{airDrag:.014,rolling:.025,aFloor:0,offC0:.035,offC1:.01,vTop:5,wheelbase:2.6,track:2}},venus:{id:`venus`,name:`Lavinia Planitia`,place:`Venus`,g:8.87,muRoad:.62,muOff:.45,halfWidth:4,shoulder:3,horizon:`#b87c29`,zenith:`#cf943a`,sun:[.15,.98,.12],sunColor:`#f0be5c`,fog:.023,exposure:1,berm:!1,curbs:!1,trees:!1,wall:null,grade:2.6,detail:.55,road:[.095,.085,.07],soilA:[.105,.095,.08],soilB:[.14,.125,.105],vehicle:{airDrag:.112,rolling:.18,aFloor:0,offC0:.28,offC1:.04,vTop:3.8,wheelbase:2.4,track:1.8}},hillclimb:{id:`hillclimb`,name:`Timberline Ridge`,place:`Hillclimb`,g:9.81,muRoad:1.06,muOff:.62,halfWidth:4.6,shoulder:2.6,horizon:`#c8d4de`,zenith:`#7b98b8`,sun:[.42,.62,.28],sunColor:`#fff6e8`,fog:.0022,exposure:1.06,berm:!1,curbs:!1,trees:!0,wall:1.8,grade:3.5,detail:.55,road:[.42,.36,.28],soilA:[.24,.26,.16],soilB:[.36,.31,.22],roadHInterp:!0,vehicle:{airDrag:.011,rolling:.05,aFloor:.45,driveFrac:1,trueSlope:!0,maxPitch:.95,smoothBump:!0,rollback:!0,vTop:24}}};function sp(e,t){let n=e.length;for(let r=0;r<12;r++){let r=Math.floor(t()*n),i=e[r].s;if(Math.min(Math.abs(i-48),e[n-1].s-Math.abs(i-48))>70)return r}return Math.floor(n*.45)}function cp(e){let t=op[e],n=ip(e),r=n.length,i=n.map(e=>({x:e.x,z:e.z,s:e.s,tx:0,tz:1,lx:1,lz:0,curvature:0,roadH:0,pit:0,pitSide:0,roughness:0,ground:0}));for(let e=0;e<r;e++){let t=i[(e-1+r)%r],n=i[(e+1)%r],a=n.x-t.x,o=n.z-t.z,s=Math.hypot(a,o)||1;a/=s,o/=s;let c=i[e];c.tx=a,c.tz=o,c.lx=o,c.lz=-a}for(let e=0;e<r;e++){let t=i[e],n=i[(e+1)%r],a=t.tx*n.tz-t.tz*n.tx,o=t.tx*n.tx+t.tz*n.tz,s=Math.hypot(n.x-t.x,n.z-t.z)||1;t.curvature=Math.atan2(a,o)/s}let a=i.map(e=>($f(e.x*.0055,e.z*.0055)-.45)*t.grade);for(let e=0;e<r;e++){let t=0;for(let n=-12;n<=12;n++)t+=a[(e+n+r)%r];i[e].roadH=t/25}let o={...t,length:i[r-1].s+Math.hypot(i[0].x-i[r-1].x,i[0].z-i[r-1].z),samples:i,hazards:[],crossers:[],hash:ap(i)};if(e===`moon`||e===`europa`)return dp(o);if(e===`titan`||e===`venus`)return fp(o);if(e===`hillclimb`)return pp(o);let s=Xf(e===`hellas`?11:e===`underwood`?29:47),c=e!==`circuit`,l=e===`hellas`?11:e===`underwood`?8:6;for(let n=0;n<l;n++){let n=i[sp(i,s)],r=s(),a=r<.4?1.15+s()*.75:r<.75?1.85+s()*.85:2.5+s()*(e===`hellas`?1.5:.9),l=s()<.5?-1:1,u=Math.max(.3,t.halfWidth-a-.9),d=l*(.35+s()*u),f=-(.55+s()*(a>2.4?.9:.45));c&&o.hazards.push({x:n.x+n.lx*d,z:n.z+n.lz*d,radius:a,depth:e===`underwood`?vp(f,a):f,kind:`pit`})}let u=e===`circuit`?6:e===`underwood`?8:9;for(let n=0;n<u;n++){let n=i[sp(i,s)],r=e===`underwood`?.26+s()*.22:.55+s()*(e===`hellas`?.85:.55),a=s()<.5?-1:1,l=Math.max(.2,t.halfWidth-r-1.1),u=e===`underwood`?a*(1.55+s()*1.5):a*s()*l;c&&o.hazards.push({x:n.x+n.lx*u,z:n.z+n.lz*u,radius:r,depth:.4,kind:`stone`})}let d=e===`circuit`?6:16;for(let e=0;e<d;e++){let e=i[Math.floor(s()*r)],n=(s()<.5?-1:1)*(t.halfWidth+1.2+s()*6);c&&o.hazards.push({x:e.x+e.lx*n,z:e.z+e.lz*n,radius:.4+s()*.9,depth:.3,kind:`stone`})}if(e===`underwood`){for(let e=0;e<5;e++){let e=i[sp(i,s)],t=s()<.5?-1:1;o.hazards.push({x:e.x+e.lx*t*(1.7+s()*1.3),z:e.z+e.lz*t*(1.7+s()*1.3),radius:.42,depth:.25,kind:`bush`})}for(let e=0;e<2;e++){let e=i[sp(i,s)],n=s()<.5?-1:1;o.hazards.push({x:e.x+e.lx*n*(t.halfWidth-.7),z:e.z+e.lz*n*(t.halfWidth-.7),radius:.28,depth:.3,kind:`log`,yaw:Math.atan2(e.tz,e.tx),span:1.15})}let e=o.length,n=(t,n,r)=>{for(let a of i){let i=Math.abs(a.s-t);i=Math.min(i,e-i);let o=Math.min(Math.abs(a.s-48),e-Math.abs(a.s-48));i<n&&o>55&&a.ground===0&&(a.ground=r)}};n(e*.16,9,2),n(e*.24,20,1),n(e*.48,16,1),n(e*.7,22,1),n(e*.84,8,2);for(let e of o.hazards){if(e.kind!==`pit`)continue;let t=0,n=1/0;i.forEach((r,i)=>{let a=(r.x-e.x)**2+(r.z-e.z)**2;a<n&&(n=a,t=i)}),i[t].ground===2&&(e.depth=Math.max(e.depth,-_p))}}let f=i[i.reduce((e,t,n)=>Math.abs(t.s-90)<Math.abs(i[e].s-90)?n:e,0)],p=e===`hellas`?3.3:e===`underwood`?2.2:2.6;c&&o.hazards.push({x:f.x+f.lx*2.1,z:f.z+f.lz*2.1,radius:p,depth:e===`hellas`?-1.15:e===`underwood`?vp(-.7,p):-.7,kind:`pit`});for(let e=0;e<r;e++){let t=i[e],n=0,r=0;for(let e of o.hazards){if(e.kind!==`pit`)continue;let i=e.x-t.x,a=e.z-t.z;if(i*i+a*a>(e.radius+1.5)**2)continue;let o=-e.depth;if(o>n){n=o;let e=i*t.lx+a*t.lz;r=Math.abs(e)<.8?0:Math.sign(e)}}t.pit=n,t.pitSide=r;let a=1/0,s=-1/0;for(let e of[-2.2,0,2.2]){let n=Q(o,t.x+t.lx*e,t.z+t.lz*e);a=Math.min(a,n),s=Math.max(s,n)}t.roughness=s-a}return o}function lp(e){let t=new Map;return e.forEach((e,n)=>{let r,i=e.x,a=e.z,o,s;e.kind===`crater`?(r=e.r*2.2,o=r,s=r):(r=e.w*1.6,o=Math.abs(e.dx)*e.len+Math.abs(e.dz)*r,s=Math.abs(e.dz)*e.len+Math.abs(e.dx)*r);for(let e=Math.floor((i-o)/16);e<=Math.floor((i+o)/16);e++)for(let r=Math.floor((a-s)/16);r<=Math.floor((a+s)/16);r++){let i=e*8192+r,a=t.get(i);a?a.push(n):t.set(i,[n])}}),t}function up(e,t,n,r,i){return mp(e,t,n).dist>i+r}function dp(e){let t=e.id,n=e.samples,r=n.length,i=Xf(t===`moon`?61:73),a=e.halfWidth+e.shoulder,o=1/0,s=-1/0,c=1/0,l=-1/0;for(let e of n)o=Math.min(o,e.x),s=Math.max(s,e.x),c=Math.min(c,e.z),l=Math.max(l,e.z);o-=90,s+=90,c-=90,l+=90;let u=(s-o)*(l-c),d=()=>({x:o+i()*(s-o),z:c+i()*(l-c)}),f=[],p=t===`moon`?8:6;for(let t=0;t<p;t++){let t=n[sp(n,i)],r=1.1+i()*1.1,a=(i()<.5?-1:1)*(.3+i()*Math.max(.3,e.halfWidth-r-.6));e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:-(.32+i()*.3),kind:`pit`})}for(let t=0;t<7;t++){let t=n[sp(n,i)],r=.3+i()*.3,a=(i()<.5?-1:1)*i()*Math.max(.2,e.halfWidth-r-.8);e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:.4,kind:`stone`})}{let t=n[n.reduce((e,t,r)=>Math.abs(t.s-90)<Math.abs(n[e].s-90)?r:e,0)];e.hazards.push({x:t.x+t.lx*1.6,z:t.z+t.lz*1.6,radius:2,depth:-.55,kind:`pit`})}if(t===`moon`){let t=Math.round(.079*u*(1-40**-2)),o=[];for(let e=0;e<t;e++)o.push((1-i()*(1-40**-2))**-.5);o.sort((e,t)=>t-e);for(let t of o){let n=i()<.03,r=n?.55+.45*i():.45*i()**2,o=n?.04+.16*r:.025+.055*i()**1.3;for(let n=0;n<8;n++){let n=d(),i=mp(e,n.x,n.z);if(!(t>=1.6&&i.dist<a+t/2*1.2)){t<1.6&&i.dist<e.halfWidth+.5&&(o=Math.min(o,.08)),f.push({kind:`crater`,x:n.x,z:n.z,r:t/2,d:o*t,rim:o*t*(.12+.3*r)});break}}}let s=n[Math.floor(r*.62)],c=s.x+s.lx*52,l=s.z+s.lz*52;f.push({kind:`crater`,x:c,z:l,r:17,d:5.8,rim:1.4});for(let t=0;t<46;t++){let t=i()*Math.PI*2,n=17*(.9+i()*1.3),r=c+Math.cos(t)*n,o=l+Math.sin(t)*n,s=.25+i()**2*1.1;up(e,r,o,s,a)&&e.hazards.push({x:r,z:o,radius:s,depth:.5,kind:`stone`})}let p=e=>e>=.8?27e-5*e**-3.68:27e-5*.8**-3.68*(e/.8)**-2.3,m=.5,h=Math.round(u*(p(m)-p(3))),g=e=>(p(m)-p(e))/(p(m)-p(3));for(let t=0;t<h;t++){let t=d(),n=i(),r=m,a=3;for(let e=0;e<40;e++){let e=.5*(r+a);g(e)<n?r=e:a=e}let o=.5*(r+a);up(e,t.x,t.z,o/2,e.halfWidth+.8)&&e.hazards.push({x:t.x,z:t.z,radius:o/2,depth:.5,kind:`stone`})}}else{let t=[.35,1.45,2.35];for(let n=0;n<260;n++){let r=t[n%3]+(i()-.5)*.3,o=Math.cos(r),s=Math.sin(r),c=d(),l=i()<.12,u=l?6+i()*8:.8+i()*2.2,p=l?2+i()*4:.15+i()*.8,m=l?60+i()*120:8+i()*40,h=+(i()<(l?.7:.35)),g=!1;for(let t=-8;t<=8;t++){let n=t/8*m;mp(e,c.x+o*n,c.z+s*n).dist<a+u*1.6&&(g=!0)}g&&l||(g&&(p=Math.min(p,.3)),f.push({kind:`ridge`,x:c.x,z:c.z,dx:o,dz:s,len:m,w:u,h:p,dbl:h}))}for(let t=0;t<40;t++){let n=d(),r=1.5+i()**2*14;if(mp(e,n.x,n.z).dist<a+r*1.2)continue;let o=.06+i()*.1;t%5>=2||f.push({kind:`crater`,x:n.x,z:n.z,r:r/2,d:o*r,rim:o*r*.25})}let o=n[Math.floor(r*.4)],s=o.x-o.lx*40,c=o.z-o.lz*40;for(let t=0;t<70;t++){let t=i()*Math.PI*2,n=Math.sqrt(i())*32,r=s+Math.cos(t)*n,o=c+Math.sin(t)*n,l=.4+i()**1.5*1.8;up(e,r,o,l,a)&&e.hazards.push({x:r,z:o,radius:l,depth:.7,kind:`stone`})}for(let t=0;t<30;t++){let t=d(),n=.4+i()*.8;up(e,t.x,t.z,n,e.halfWidth+1)&&e.hazards.push({x:t.x,z:t.z,radius:n,depth:.5,kind:`stone`})}}e.relief=f,e.reliefHash=lp(f);for(let t=0;t<r;t++){let r=n[t],i=0,a=0;for(let t of e.hazards){if(t.kind!==`pit`)continue;let e=t.x-r.x,n=t.z-r.z;if(e*e+n*n>(t.radius+1.5)**2)continue;let o=-t.depth;if(o>i){i=o;let t=e*r.lx+n*r.lz;a=Math.abs(t)<.8?0:Math.sign(t)}}r.pit=i,r.pitSide=a;let o=1/0,s=-1/0;for(let t of[-2.2,0,2.2]){let n=Q(e,r.x+r.lx*t,r.z+r.lz*t);o=Math.min(o,n),s=Math.max(s,n)}r.roughness=s-o}return e}function fp(e){let t=e.id,n=e.samples,r=n.length,i=Xf(t===`titan`?83:97),a=e.halfWidth+e.shoulder,o=1/0,s=-1/0,c=1/0,l=-1/0;for(let e of n)o=Math.min(o,e.x),s=Math.max(s,e.x),c=Math.min(c,e.z),l=Math.max(l,e.z);o-=200,s+=200,c-=200,l+=200;let u=()=>({x:o+i()*(s-o),z:c+i()*(l-c)}),d=[];if(t===`titan`){for(let t=0;t<65;t++){let t=u(),n=.32+(i()-.5)*.22,r=Math.cos(n),o=Math.sin(n),s=55+i()*95,c=16+i()*18,l=3.2+i()*6,f=!0;for(let n=-s;n<=s;n+=14)if(mp(e,t.x+r*n,t.z+o*n).dist<a+c*.95){f=!1;break}f&&d.push({kind:`ridge`,x:t.x,z:t.z,dx:r,dz:o,len:s,w:c,h:l,dbl:0})}for(let t=0;t<28;t++){let t=u(),n=3+i()*7;mp(e,t.x,t.z).dist<a+n*1.4||d.push({kind:`crater`,x:t.x,z:t.z,r:n,d:.25+i()*.45,rim:0})}for(let t=0;t<6;t++){let t=n[sp(n,i)],r=1.2+i()*1.1,a=(i()<.5?-1:1)*(.7+i()*Math.max(.3,e.halfWidth-r-.8));e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:-(.22+i()*.16),kind:`pit`})}for(let t=0;t<110;t++){let t=u(),n=.35+i()**1.6*1.45;up(e,t.x,t.z,n,e.halfWidth+.8)&&e.hazards.push({x:t.x,z:t.z,radius:n,depth:.45,kind:`stone`})}for(let t=0;t<7;t++){let t=n[sp(n,i)],r=.45+i()*.45,a=(i()<.5?-1:1)*(1.2+i()*Math.max(.3,e.halfWidth-r-1.1));e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:.45,kind:`stone`})}}else{for(let t of[.45,2.05])for(let n=0;n<38;n++){let n=u(),r=t+(i()-.5)*.32,o=Math.cos(r),s=Math.sin(r),c=45+i()*90,l=12+i()*16,f=1.6+i()*3,p=!0;for(let t=-c;t<=c;t+=14)if(mp(e,n.x+o*t,n.z+s*t).dist<a+l*.9){p=!1;break}p&&d.push({kind:`ridge`,x:n.x,z:n.z,dx:o,dz:s,len:c,w:l,h:f,dbl:0})}for(let t=0;t<10;t++){let t=u(),n=14+i()*24;if(mp(e,t.x,t.z).dist<a+n*1.1)continue;let r=n*(.04+i()*.04);d.push({kind:`crater`,x:t.x,z:t.z,r:n/2,d:r,rim:r*.22})}for(let t=0;t<6;t++){let t=n[sp(n,i)],r=1.2+i()*1.1,a=(i()<.5?-1:1)*(.7+i()*Math.max(.3,e.halfWidth-r-.8));e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:-(.24+i()*.16),kind:`pit`})}for(let t=0;t<120;t++){let t=u(),n=.4+i()**1.5*1.55;up(e,t.x,t.z,n,e.halfWidth+.8)&&e.hazards.push({x:t.x,z:t.z,radius:n,depth:.55,kind:`stone`})}for(let t=0;t<7;t++){let t=n[sp(n,i)],r=.45+i()*.45,a=(i()<.5?-1:1)*(1.2+i()*Math.max(.3,e.halfWidth-r-1.1));e.hazards.push({x:t.x+t.lx*a,z:t.z+t.lz*a,radius:r,depth:.55,kind:`stone`})}}e.relief=d,e.reliefHash=lp(d);for(let t=0;t<r;t++){let r=n[t],i=0,a=0;for(let t of e.hazards){if(t.kind!==`pit`)continue;let e=t.x-r.x,n=t.z-r.z;if(e*e+n*n>(t.radius+1.5)**2)continue;let o=-t.depth;if(o>i){i=o;let t=e*r.lx+n*r.lz;a=Math.abs(t)<.8?0:Math.sign(t)}}r.pit=i,r.pitSide=a;let o=1/0,s=-1/0;for(let t of[-2.2,0,2.2]){let n=Q(e,r.x+r.lx*t,r.z+r.lz*t);o=Math.min(o,n),s=Math.max(s,n)}r.roughness=s-o}return e}function pp(e){let t=e.samples,n=t.length,r=e=>{let t=Math.max(0,Math.min(1,e));return t*t*(3-2*t)},i=Math.tan(30*Math.PI/180),a=Math.tan(12*Math.PI/180),o=Math.tan(44*Math.PI/180),s=e=>e<85?0:e<110?i*r((e-85)/25):e<175?i:e<195?i+(a-i)*r((e-175)/20):e<222?a:e<238?a+(o-a)*r((e-222)/16):e<258?o:e<276?o*(1-r((e-258)/18)):0,c=0;for(let e=0;e<n;e++){let n=t[e];if(e>0&&n.s<=278){let r=t[e-1],i=n.s-r.s,a=.5*(r.s+n.s);c+=s(a)*i}n.s<=278&&(n.roadH=c)}for(let e=0;e<n;e++){let n=t[e];n.s<=278||(n.roadH=n.s<340?c:n.s<745?c*(1-r((n.s-340)/405)):0)}let l=Xf(131),u=[],d=e.halfWidth+e.shoulder;for(let r=0;r<n;r+=8){let n=t[r];if(!(n.s<75||n.s>310))for(let t of[-1,1]){let r=d+14+l()*14,i=n.x+n.lx*t*r,a=n.z+n.lz*t*r;mp(e,i,a).dist<d+10||u.push({kind:`ridge`,x:i,z:a,dx:n.tx,dz:n.tz,len:36+l()*22,w:22+l()*10,h:3.2+l()*3,dbl:0})}}for(let r=0;r<65;r++){let r=t[Math.floor(l()*n)],i=l()<.5?-1:1,a=.45+l()*1.1,o=i*(e.halfWidth+1.4+l()*14),s=r.x+r.lx*o,c=r.z+r.lz*o;up(e,s,c,a,e.halfWidth+.9)&&e.hazards.push({x:s,z:c,radius:a,depth:.5,kind:`stone`})}for(let n=0;n<5;n++){let n=t[sp(t,l)];if(n.s>205&&n.s<285)continue;let r=.3+l()*.2,i=(l()<.5?-1:1)*(e.halfWidth-r-.55);e.hazards.push({x:n.x+n.lx*i,z:n.z+n.lz*i,radius:r,depth:.35,kind:`stone`})}e.relief=u,e.reliefHash=lp(u);for(let r=0;r<n;r++){let n=t[r],i=1/0,a=-1/0;for(let t of[-2.2,0,2.2]){let r=Q(e,n.x+n.lx*t,n.z+n.lz*t);i=Math.min(i,r),a=Math.max(a,r)}n.roughness=a-i}return e}function mp(e,t,n){let r=Math.floor(t/Yf),i=Math.floor(n/Yf),a=0,o=1/0,s=r=>{let i=e.samples[r],s=t-i.x,c=n-i.z,l=s*s+c*c;l<o&&(o=l,a=r)};for(let t=-2;t<=2;t++)for(let n=-2;n<=2;n++){let a=e.hash.get((r+t)*8192+(i+n));if(a)for(let e of a)s(e)}let c=e.samples.length;if(o>1296){let t=e.samples.length;for(let e=0;e<t;e+=8)s(e);let n=Math.max(0,a-10),r=Math.min(t-1,a+10);for(let e=n;e<=r;e++)s(e)}let l=e.samples[a],u=t-l.x,d=n-l.z,f=u*l.lx+d*l.lz,p=l.roadH;if(e.roadHInterp){let t=u*l.tx+d*l.tz,n=t>=0?a:(a-1+c)%c,r=t>=0?(a+1)%c:a,i=e.samples[r].s-e.samples[n].s;i<=0&&(i+=e.length);let o=t>=0?t:i+t,s=Math.min(1,Math.max(0,o/i));p=e.samples[n].roadH+(e.samples[r].roadH-e.samples[n].roadH)*s}return{index:a,s:l.s,lateral:f,dist:Math.abs(f),tx:l.tx,tz:l.tz,lx:l.lx,lz:l.lz,roadH:p,pit:l.pit,pitSide:l.pitSide,roughness:l.roughness,ground:l.ground}}var hp=.3,gp=.13,_p=.14;function vp(e,t){return-Math.min(-e,hp,gp*t)}var yp=.11;function bp(e,t,n,r){let i=e.samples.length,a=e.samples,o=a[t],s=o.s+(n-o.x)*o.tx+(r-o.z)*o.tz,c=t;for(;a[(c-1+i)%i].ground===2&&c!==(t+1)%i;)c=(c-1+i)%i;let l=t;for(;a[(l+1)%i].ground===2&&l!==(t-1+i)%i;)l=(l+1)%i;let u=e.length,d=a[c].s-1,f=a[l].s+1,p=s;c>l&&(f+=u,p<d&&(p+=u));let m=Math.max(0,Math.min(1,(p-(d-2))/4,(f+2-p)/4));return m*m*(3-2*m)}function Q(e,t,n){let r=mp(e,t,n),i=($f(t*.045,n*.045)-.5)*e.detail,a=($f(t*.007,n*.007)-.45)*e.grade*.35,o=r.roadH+a+i,s=e.halfWidth+e.shoulder;if(r.dist<s){let t=r.dist<=e.halfWidth?0:(r.dist-e.halfWidth)/e.shoulder,n=t*t*(3-2*t);o=r.roadH*(1-n)+o*n}if(e.berm&&Math.abs(r.dist-e.halfWidth)<.85){let t=1-Math.abs(r.dist-e.halfWidth)/.85;o+=.28*t*t}let c=e.samples[r.index].ground;if(c===2&&r.dist<e.halfWidth+.6){let i=Math.max(0,1-r.dist/(e.halfWidth+.2));o-=yp*i*bp(e,r.index,t,n)}else c===1&&r.dist<e.halfWidth&&(o-=.07);if(e.curbs&&Math.abs(r.dist-e.halfWidth)<.4){let t=1-Math.abs(r.dist-e.halfWidth)/.4;o+=.06*t}for(let r of e.hazards){let i=t-r.x,a=n-r.z,s=i*i+a*a,c=r.radius;if(s>=c*c)continue;let l=Math.sqrt(s)/c;if(r.kind===`pit`){if(e.id===`underwood`){o+=r.depth*.5*(1+Math.cos(Math.PI*l));continue}let t=Math.exp(-((l-.84)*(l-.84))/.0075)*.22,n=l<.93?Math.cos(l/.93*Math.PI*.5)**1.25:0;o+=t+r.depth*n}}return e.reliefHash&&(o+=xp(e,t,n)),o}function xp(e,t,n){let r=e.reliefHash.get(Math.floor(t/16)*8192+Math.floor(n/16));if(!r)return 0;let i=0;for(let a of r)i+=Sp(e.relief[a],t,n);return i}function Sp(e,t,n){let r=t-e.x,i=n-e.z;if(e.kind===`crater`){let t=Math.sqrt(r*r+i*i)/e.r;return t>=2.2?0:t<1?-e.d+(e.d+e.rim)*t*t:e.rim*(1/(t*t*t)-1/(2.2*2.2*2.2))/.9060856498873028}let a=r*e.dx+i*e.dz,o=Math.abs(r*e.dz-i*e.dx)/e.w;if(o>=1.6||Math.abs(a)>=e.len)return 0;let s=Math.abs(a)/e.len,c=s<.75?1:1-(s-.75)/.25*((s-.75)/.25),l=e=>Math.exp(-(e*e)),u=e.dbl?l((o-.45)/.28)+l((o+.45)/.28)-.1*l(o/.2):l(o/.55);return e.h*c*u*(1-o/1.6)}function Cp(e){return{fx:-Math.sin(e),fz:-Math.cos(e),lx:-Math.cos(e),lz:Math.sin(e)}}function wp(e){let t=e.id===`hellas`?[`djepa`,`ipad`,`sgdrive`]:[`jepa`,`vla`,`safety`,`apex`],n=t.length===3?[{back:16,lat:0},{back:16,lat:0},{back:16,lat:0}]:[{back:9,lat:-2.15},{back:9,lat:2.15},{back:16,lat:-2.15},{back:16,lat:2.15}];return t.map((t,r)=>Tp(e,t,n[r]))}function Tp(e,t,n){{let r=(48-n.back+e.length)%e.length,i=0,a=1/0;for(let t=0;t<e.samples.length;t++){let n=Math.abs(e.samples[t].s-r),o=Math.min(n,e.length-n);o<a&&(a=o,i=t)}let o=e.samples[i],s=Math.atan2(-o.tx,-o.tz),c=o.x+o.lx*n.lat,l=o.z+o.lz*n.lat,u=Q(e,c,l);return{id:t,x:c,z:l,yaw:s,v:0,wheel:0,throttle:0,brake:0,pitch:0,roll:0,slip:0,h:u,prevH:u,traveled:0,need:n.back+e.length,finished:null,surprise:0,forecastV:0,forecastPitch:0,due:0,onRoad:!0,nearest:i,prevS:o.s,bite:0}}}var Ep=class extends Ls{constructor(e){super(e),this.type=_}parse(e){let t=function(e,t){switch(e){case 1:throw Error(`THREE.HDRLoader: Read Error: `+(t||``));case 2:throw Error(`THREE.HDRLoader: Write Error: `+(t||``));case 3:throw Error(`THREE.HDRLoader: Bad File Format: `+(t||``));default:case 4:throw Error(`THREE.HDRLoader: Memory Error: `+(t||``))}},n=function(e,t,n){t||=1024;let r=e.pos,i=-1,a=0,o=``,s=String.fromCharCode.apply(null,new Uint16Array(e.subarray(r,r+128)));for(;0>(i=s.indexOf(`
`))&&a<t&&r<e.byteLength;)o+=s,a+=s.length,r+=128,s=String.fromCharCode.apply(null,new Uint16Array(e.subarray(r,r+128)));return-1<i&&(!1!==n&&(e.pos+=a+i+1),o+s.slice(0,i))},r=function(e){let r=/^#\?(\S+)/,i=/^\s*GAMMA\s*=\s*(\d+(\.\d+)?)\s*$/,a=/^\s*EXPOSURE\s*=\s*(\d+(\.\d+)?)\s*$/,o=/^\s*FORMAT=(\S+)\s*$/,s=/^\s*\-Y\s+(\d+)\s+\+X\s+(\d+)\s*$/,c={valid:0,string:``,comments:``,programtype:`RGBE`,format:``,gamma:1,exposure:1,width:0,height:0},l,u;for((e.pos>=e.byteLength||!(l=n(e)))&&t(1,`no header found`),(u=l.match(r))||t(3,`bad initial token`),c.valid|=1,c.programtype=u[1],c.string+=l+`
`;l=n(e),!1!==l;)if(c.string+=l+`
`,l.charAt(0)===`#`)c.comments+=l+`
`;else if((u=l.match(i))&&(c.gamma=parseFloat(u[1])),(u=l.match(a))&&(c.exposure=parseFloat(u[1])),(u=l.match(o))&&(c.valid|=2,c.format=u[1]),(u=l.match(s))&&(c.valid|=4,c.height=parseInt(u[1],10),c.width=parseInt(u[2],10)),c.valid&2&&c.valid&4)break;return c.valid&2||t(3,`missing format specifier`),c.valid&4||t(3,`missing image size specifier`),c},i=function(e,n,r){let i=n;if(i<8||i>32767||e[0]!==2||e[1]!==2||e[2]&128)return new Uint8Array(e);i!==(e[2]<<8|e[3])&&t(3,`wrong scanline width`);let a=new Uint8Array(4*n*r);a.length||t(4,`unable to allocate buffer space`);let o=0,s=0,c=4*i,l=new Uint8Array(4),u=new Uint8Array(c),d=r;for(;d>0&&s<e.byteLength;){s+4>e.byteLength&&t(1),l[0]=e[s++],l[1]=e[s++],l[2]=e[s++],l[3]=e[s++],(l[0]!=2||l[1]!=2||(l[2]<<8|l[3])!=i)&&t(3,`bad rgbe scanline format`);let n=0,r;for(;n<c&&s<e.byteLength;){r=e[s++];let i=r>128;if(i&&(r-=128),(r===0||n+r>c)&&t(3,`bad scanline data`),i){let t=e[s++];for(let e=0;e<r;e++)u[n++]=t}else u.set(e.subarray(s,s+r),n),n+=r,s+=r}let f=i;for(let e=0;e<f;e++){let t=0;a[o]=u[e+t],t+=i,a[o+1]=u[e+t],t+=i,a[o+2]=u[e+t],t+=i,a[o+3]=u[e+t],o+=4}d--}return a},a=function(e,t,n,r){let i=2**(e[t+3]-128)/255;n[r+0]=e[t+0]*i,n[r+1]=e[t+1]*i,n[r+2]=e[t+2]*i,n[r+3]=1},o=function(e,t,n,r){let i=2**(e[t+3]-128)/255;n[r+0]=br.toHalfFloat(Math.min(e[t+0]*i,65504)),n[r+1]=br.toHalfFloat(Math.min(e[t+1]*i,65504)),n[r+2]=br.toHalfFloat(Math.min(e[t+2]*i,65504)),n[r+3]=br.toHalfFloat(1)},c=new Uint8Array(e);c.pos=0;let l=r(c),u=l.width,d=l.height,f=i(c.subarray(c.pos),u,d),p,m,h;switch(this.type){case g:h=f.length/4;let e=new Float32Array(h*4);for(let t=0;t<h;t++)a(f,t*4,e,t*4);p=e,m=g;break;case _:h=f.length/4;let t=new Uint16Array(h*4);for(let e=0;e<h;e++)o(f,e*4,t,e*4);p=t,m=_;break;default:throw Error(`THREE.HDRLoader: Unsupported type: `+this.type)}return{width:u,height:d,data:p,header:l.string,gamma:l.gamma,exposure:l.exposure,type:m,colorSpace:Ue,minFilter:s,magFilter:s,generateMipmaps:!1,flipY:!0}}setDataType(e){return this.type=e,this}};function Dp(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function Op(e,t){let n=Math.sin(e*127.1+t*311.7)*43758.5453;return n-Math.floor(n)}function kp(e,t){let n=Math.floor(e),r=Math.floor(t),i=e-n,a=t-r,o=i*i*(3-2*i),s=a*a*(3-2*a),c=Op(n,r),l=Op(n+1,r),u=Op(n,r+1),d=Op(n+1,r+1);return c+(l-c)*o+(u-c)*s+(c-l-u+d)*o*s}function Ap(e,t){let n=kp(e*.045+17,t*.045-5)*.75+kp(e*.19,t*.19)*.25;return Math.min(1,Math.max(0,(n-.66)/.08))}function jp(e){let t=[],n=e.samples.length,r=[],i=-1;for(let t=0;t<n;t++){let n=e.samples[t].ground===2;n&&i<0&&(i=t),!n&&i>=0&&(r.push([i,t-1]),i=-1)}i>=0&&r.push([i,n-1]);let a=Dp(71);for(let[n,i]of r){let r=e.samples[Math.round((n+i)/2)],o=(i-n+1)*2/2,s=[];for(let t of[-1,1]){let n=[],i=a()*6,c=a()*6,l=(a()-.5)*.6;for(let a=0;a<=85;a+=1.5){let s=l*a+(a>8?7*Math.sin(a/16+i)+3*Math.sin(a/6.5+c):0)*Math.min(1,(a-8)/12),u=t*a,d=r.x+r.lx*u+r.tx*s,f=r.z+r.lz*u+r.tz*s,p=mp(e,d,f),m=Math.abs(p.s-r.s)>o+25&&Math.abs(p.s-r.s)<e.length-o-25;if(a>e.halfWidth+4&&m&&p.dist<e.halfWidth+9)break;let h=p.dist<e.halfWidth+1.2&&!m,g=h?Math.min(o*.75,6):1.1+.9*kp(a*.08+i,t)+(a<14?(14-a)*.25:0);n.push({x:d,z:f,hw:g,ford:h})}t<0?s.push(...n.reverse()):s.push(...n.slice(1))}t.push(s)}return t}function Mp(e,t,n){let r=1/0;for(let i of e)for(let e of i){let i=Math.hypot(t-e.x,n-e.z)-e.hw;i<r&&(r=i)}return r}function Np(e,t,n,r,i,a,o,s){let c=Dp(n),l=[],u=(e,t)=>Math.floor(e/4)*65536+Math.floor(t/4),d=(e,t,n)=>{for(let r=-1;r<=1;r++)for(let i=-1;i<=1;i++){let a=s.get(u(e+r*4,t+i*4));if(a){for(let r=0;r<a.length;r+=3)if(Math.hypot(a[r]-e,a[r+1]-t)<Math.max(n,a[r+2]))return!1}}return!0};for(let n=0;n<r*8&&l.length<r;n++){let n=e.samples[Math.floor(c()*e.samples.length)],r=c()<.5?-1:1,f=c(),p=r*(e.halfWidth+i+(a-i)*f*f*.6+(a-i)*f*.4),m=n.x+n.lx*p+n.tx*(c()-.5)*2,h=n.z+n.lz*p+n.tz*(c()-.5)*2;if(mp(e,m,h).dist<e.halfWidth+i||Mp(t,m,h)<1.2||!d(m,h,o))continue;let g=u(m,h),_=s.get(g);_?_.push(m,h,o):s.set(g,[m,h,o]),l.push({x:m,z:h,r:c()})}return l}function Pp(e,t){let n=new Map,r=Np(e,t,101,2600,2.6,60,3.4,n),i=Np(e,t,202,2400,2.2,45,2.6,n),a=Np(e,t,303,900,1.8,14,1.6,n),o=Dp(404),s=e=>[.78+.3*e,.8+.28*e,.72+.26*o()],c=[];for(let e of r){let t=e.r<.55?0:1,n=15+o()*12,r={h:n*.8,r:.17+o()*.2,ry:o()*6,tiltX:0,tiltZ:0},i=n*(.42+o()*.12);c.push({kind:`tall`,x:e.x,z:e.z,variant:t,crownY:n-i,crownH:i,ry:o()*6.28,tint:s(o()),trunk:r})}for(let e of i){let t=e.r<.5?0:1,n=4+o()*8;c.push({kind:`young`,x:e.x,z:e.z,variant:t,crownY:-.1,crownH:n,ry:o()*6.28,tint:s(o())})}for(let e of a){let t=e.r<.5?0:1,n=1.2+o()*2.6;c.push({kind:`sap`,x:e.x,z:e.z,variant:t,crownY:-.05,crownH:n,ry:o()*6.28,tint:s(o())})}for(let e of c)e.trunk&&(e.trunk.tiltX=(o()-.5)*.04,e.trunk.tiltZ=(o()-.5)*.04);return c}function Fp(e,t,n,r){let i=Dp(505),a=new Map,o={},s=(e,t,n)=>{(o[e]??=[])[t]=n},c=r.logA;if(c){let t=[];for(let r of e.hazards){if(r.kind!==`log`)continue;let e=(r.span??1.2)*2;t.push({x:r.x,z:r.z,yOff:n(r.x,r.z)-.04,exact:!0,s:1,wide:e/c.x,flat:r.radius*2.1/c.y,deep:r.radius*2.1/c.z,ry:r.yaw??0})}s(`dead_tree_trunk_phys`,0,t)}for(let[n,r,o]of[[`dead_tree_trunk`,70,[1,1.9]],[`dead_tree_trunk_02`,45,[.9,1.6]]]){let c=[];for(let s of Np(e,t,n.length*31+7,r,1.9,16,3.5,a)){let t=mp(e,s.x,s.z),n=Math.atan2(t.tz,t.tx),r=i()<.6?(i()-.5)*.5:(i()-.5)*2.6,a=o[0]+i()*(o[1]-o[0]);c.push({x:s.x,z:s.z,yOff:-.06*a,s:a,ry:-n+r+(i()<.5?Math.PI:0)})}s(n,0,c)}{let n=[];for(let r of Np(e,t,606,60,2,22,3,a))n.push({x:r.x,z:r.z,yOff:-.05,s:.7+i()*.6,ry:i()*6.28});s(`tree_stump_01`,0,n)}let l=r.rockParts;if(l.length){let n=l.map(()=>[]),r=Np(e,t,707,900,1.7,30,1.2,a);for(let e of r){let r=Ap(e.x,e.z),a=Mp(t,e.x,e.z)<2.5;if(r<.3&&!a&&i()>.06)continue;let o=i()<.15?.45+i()*.5:.12+i()*.25,s=Math.floor(i()*l.length);n[s].push({x:e.x,z:e.z,yOff:-l[s].y*o*.3,s:o,ry:i()*6.28,flat:.8+i()*.4})}n.forEach((e,t)=>s(`rock_moss_set_01`,t,e))}if(r.branchParts){let n=Array.from({length:r.branchParts},()=>[]);for(let o of Np(e,t,808,260,1,12,1,a))n[Math.floor(i()*r.branchParts)].push({x:o.x,z:o.z,yOff:-.03,s:.9+i()*1.2,ry:i()*6.28});n.forEach((e,t)=>s(`dry_branches_medium_01`,t,e))}return o}function Ip(e,t,n,r){let i=Dp(909),a=new Map,o=[];for(let t of e.hazards)t.kind===`bush`&&o.push({x:t.x,z:t.z,yOff:n(t.x,t.z),exact:!0,s:.85+t.x%.3,ry:t.z});let s=[];for(let n of Np(e,t,910,1400,1,26,.9,a)){let t=mp(e,n.x,n.z).dist-e.halfWidth<2?.8+i()*.6:1+i()*1,r=i()*6.28,a=.75+.3*i(),o=.85+.2*i(),c=.7+.2*i();s.push({x:n.x,z:n.z,yOff:-.03,s:t,ry:r,tint:[a,o,c]})}let c=[];for(let n of Np(e,t,911,500,1.7,30,1.6,a))c.push({x:n.x,z:n.z,yOff:-.05,s:1+i()*1.8,ry:i()*6.28});let l=[];if(r)for(let n of Np(e,t,912,300,1.8,30,1.6,a))l.push({x:n.x,z:n.z,yOff:-.05,s:.9+i()*1.4,ry:i()*6.28});return{phys:o,ferns:s,shrubs:c,extra:l}}function Lp(e,t,n){let r=[],i=e.samples.length,a=[],o=-1;for(let t=0;t<i;t++){let n=e.samples[t].ground===2;n&&o<0&&(o=t),!n&&o>=0&&(a.push([o,t-1]),o=-1)}return o>=0&&a.push([o,i-1]),a.forEach(([a,o],s)=>{let c=e.samples[Math.round((a+o)/2)],l=0,u=0,d=1/0;for(let t=a;t<=o;t++){let r=e.samples[t];for(let t of[-1,1]){let i=t*(e.halfWidth-.5);l+=n(r.x+r.lx*i,r.z+r.lz*i),u++}d=Math.min(d,n(r.x,r.z))}let f=1/0;for(let t of[a-3,a-2,a-1,o+1,o+2,o+3]){let r=e.samples[(t+i)%i];f=Math.min(f,n(r.x,r.z))}let p=Math.max(Math.min(l/u-.06,f-.05),d+.05),m=t[s]??[],h=m[0],g=m[m.length-1],_=h&&g&&n(g.x,g.z)>n(h.x,h.z)?-1:1;r.push({x:c.x,z:c.z,tx:c.tx,tz:c.tz,lx:c.lx,lz:c.lz,a0:e.samples[a].s-c.s-6,a1:e.samples[o].s-c.s+6,lat:17,level:p,floor:d,flow:_})}),r}function Rp(e,t){let n=Dp(505),r=[];for(let i of t)for(let t=0;t<i.length-1;t++){let a=i[t],o=i[t+1],s=o.x-a.x,c=o.z-a.z,l=Math.hypot(s,c)||1;for(let t=0;t<3;t++){let t=n(),i=n()<.5?-1:1,o=n()<.25,u=o?(n()-.5)*1.2*a.hw:i*a.hw*(.75+n()*.55),d=a.x+s*t-c/l*u,f=a.z+c*t+s/l*u,p=n(),m=.07+.24*p*p*p+(o?.04:0),h=n()*Math.PI*2,g=.45+n()*.35,_=.8+n()*.5,v=.75+n()*.35;mp(e,d,f).dist<e.halfWidth+1.6||r.push({x:d,z:f,yOff:-m*g*(o?.45:.25),s:m,ry:h,wide:_,flat:g,tint:[v,v*.97,v*.92]})}}return r}var zp=[{whorls:18,branches:[6,8],radius:.34,seed:7},{whorls:16,branches:[6,7],radius:.31,seed:19}];function Bp(e){let t=zp[e],n=Dp(t.seed),r=[],i=[],a=[],o=[],s=[],c=(e,t,n)=>new V(e,t,n),l=(e,t,n,s,c)=>(r.push(e.x,e.y,e.z),i.push(t.x,t.y,t.z),a.push(n,s),o.push(c,c,c),r.length/3-1),u=e=>t.radius*Math.max(0,1-e)**.92*Math.min(1,.55+e*6),d=(e,t,n,r,i,a,o,u)=>{let d=[];for(let s of[0,.5,1]){let f=e.clone().addScaledVector(t,n*s);f.y-=r*s*s;let p=a*(.45+.55*Math.min(1,s*1.6)),m=c(f.x,0,f.z);m.lengthSq()<1e-8&&m.copy(t).setY(0),m.normalize();let h=m.multiplyScalar(.85).add(c(0,.55,0)).normalize(),g=u*(.4+.75*s**.75),_=.006+.988*s,v=o===0?.5:0;d.push([l(f.clone().addScaledVector(i,-p),h,_,v+.004,g),l(f.clone().addScaledVector(i,p),h,_,v+.496,g)])}for(let e=0;e<2;e++){let[t,n]=d[e],[r,i]=d[e+1];s.push(t,r,n,n,r,i)}};for(let e=0;e<t.whorls;e++){let r=.03+.86*(e+(n()-.5)*.5)/(t.whorls-1),i=u(r),a=t.branches[0]+Math.floor(n()*(t.branches[1]-t.branches[0]+1)),o=n()*Math.PI*2,s=.62+.38*r;for(let e=0;e<a;e++){let t=o+e/a*Math.PI*2+(n()-.5)*.5,l=i*(.85+n()*.3),u=(r<.5?-.32+r*.4:-.12+(r-.5)*.6)+(n()-.5)*.12,f=c(Math.cos(t)*Math.cos(u),Math.sin(u),Math.sin(t)*Math.cos(u)),p=c(Math.cos(t)*.006,r,Math.sin(t)*.006),m=l*(.12+.18*(1-r)),h=c(-Math.sin(t),0,Math.cos(t)),g=(n()-.5)*.5;d(p,f,l,m,h.clone().applyAxisAngle(f,g),l*.24,e%2?0:1,s);let _=h.clone().applyAxisAngle(f,g+1.25);d(p.clone().addScaledVector(f,l*.08),f,l*.88,m*.9,_,l*.17,e%2?1:0,s*.92)}}for(let e of[0,Math.PI/2]){let t=c(Math.cos(e),0,Math.sin(e));d(c(0,.84,0),c(0,1,0),.17,0,t,.035,0,1)}let f=s.length,p=r.length/3;for(let[e,t]of[[0,.011],[1,.0015]])for(let n=0;n<=6;n++){let r=n/6*Math.PI*2;l(c(Math.cos(r)*t,e,Math.sin(r)*t),c(Math.cos(r),.1,Math.sin(r)).normalize(),n/6,e*4,.8)}for(let e=0;e<6;e++){let t=p+e,n=p+6+1+e;s.push(t,n,t+1,t+1,n,n+1)}let m=new Lr;return m.setAttribute(`position`,new K(r,3)),m.setAttribute(`normal`,new K(i,3)),m.setAttribute(`uv`,new K(a,2)),m.setAttribute(`color`,new K(o,3)),m.setIndex(s),m.addGroup(0,f,0),m.addGroup(f,s.length-f,1),m.computeBoundingSphere(),m}function Vp(e=!1){let t=new X({color:16777215,roughness:.82,metalness:0,alphaTest:.42,side:2,vertexColors:!0});return t.onBeforeCompile=t=>{if(t.fragmentShader=t.fragmentShader.replace(`#include <normal_fragment_begin>`,`#include <normal_fragment_begin>
#ifdef DOUBLE_SIDED
  normal *= faceDirection;
#endif`),e){t.fragmentShader=t.fragmentShader.replace(`#include <color_fragment>`,`#include <color_fragment>
diffuseColor.rgb = mix(vec3(dot(diffuseColor.rgb, vec3(0.299, 0.587, 0.114))), diffuseColor.rgb, 1.9) * vec3(0.9, 1.06, 0.82);`),t.fragmentShader=t.fragmentShader.replace(`#include <emissivemap_fragment>`,`#include <emissivemap_fragment>
totalEmissiveRadiance += diffuseColor.rgb * 0.07;`);let e=Ac.lights_fragment_begin,n=e.replace(`directionalLightShadow.shadowIntensity,`,`directionalLightShadow.shadowIntensity * 0.5,`);n!==e&&(t.fragmentShader=t.fragmentShader.replace(`#include <lights_fragment_begin>`,n))}},t.customProgramCacheKey=()=>e?`woods-crown-v3`:`woods-crown`,t}var Hp=`woods_v2`;function Up(){try{let e=new URLSearchParams(window.location.search).get(`woodslook`);if(e==="default"||e===`woods_v2`||e===`woods_v3`)return e}catch{}return Hp}var Wp=`/assets/woods`,Gp={fog:[.6441,.6416,.5795],fogDensity:.017,exposure:.95,sun:{color:`#fff0dc`,intensity:2.1},hemi:{sky:`#cfd6d2`,ground:`#3a3020`,intensity:.55},envIntensity:.35,floorTile:3,sets:{mud:2.25,stone:2,bed:2.9,moss:1.3},track:{width:12,length:24}},Kp={exposure:.95,sun:{color:`#ffe9cf`,intensity:2.6},hemi:{sky:`#b6d0a8`,ground:`#86592f`,intensity:2},envIntensity:1.8,groundEnv:2.2,groundSpec:.4,aoK:.25,water:{refl:.3,ripple:.2,alpha0:.42},fogDensity:.0125,floorTile:2},qp=`
  float wHash(vec2 p) { return fract(sin(p.x * 127.1 + p.y * 311.7) * 43758.5453); }
  float wNoise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    float a = wHash(i), b = wHash(i + vec2(1.0, 0.0)), c = wHash(i + vec2(0.0, 1.0)), d = wHash(i + vec2(1.0, 1.0));
    return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
  }
  float stoneMask(vec2 w) {
    float n = wNoise(w * 0.045 + vec2(17.0, -5.0)) * 0.75 + wNoise(w * 0.19) * 0.25;
    return clamp((n - 0.66) / 0.08, 0.0, 1.0);
  }
  vec3 blendN(vec3 a, vec3 b) { return normalize(vec3(a.xy + b.xy, a.z * b.z)); }
  vec3 unpackN(vec4 t) { return t.xyz * 2.0 - 1.0; }
`,Jp=`
  void woodsFloor(vec2 w, out vec3 col, out vec3 nrm, out float rough) {
    float n1 = wNoise(w * 0.06);
    float n2 = wNoise(w * 0.23 + 3.1);
    vec2 r = mat2(0.8, -0.6, 0.6, 0.8) * w;
    vec4 fa = texture2D(floorMap, w / floorTile);
    vec4 fb = texture2D(floorMap, r / (floorTile * 2.37) + 0.31);
    float ab = smoothstep(0.3, 0.7, wNoise(w * 0.11 + 9.0));
    col = mix(fa.rgb, fb.rgb, ab * 0.6);
    nrm = normalize(mix(unpackN(texture2D(floorNor, w / floorTile)), unpackN(texture2D(floorNor, r / (floorTile * 2.37) + 0.31)), ab * 0.6));
    rough = mix(texture2D(floorRough, w / floorTile).g, 0.92, 0.3);
    float mw = smoothstep(0.38, 0.62, n1 * 0.7 + n2 * 0.3);
    col = mix(col, texture2D(mossMap, w / mossTile).rgb * vec3(0.85, 1.0, 0.8), mw * 0.85);
    nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));
    float sw = stoneMask(w);
    col = mix(col, texture2D(stoneMap, w / stoneTile).rgb * vec3(0.9, 0.92, 0.9), sw);
    nrm = normalize(mix(nrm, unpackN(texture2D(stoneNor, w / stoneTile)), sw));
    rough = mix(rough, texture2D(stoneRough, w / stoneTile).g, sw);
    col *= 0.82 + 0.3 * n2;
    // shaded floor under a closed canopy: darker and less saturated than the open-sky scans
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
  }
`,Yp=(()=>{let e=(e,t,n)=>{if(!e.includes(t))throw Error(`woods v3 floor patch: ${t}`);return e.replace(t,n)},t=e(Jp,`rough = mix(texture2D(floorRough, w / floorTile).g, 0.92, 0.3);`,`vec4 oa = texture2D(floorRough, w / floorTile);
    vec4 ob = texture2D(floorRough, r / (floorTile * 2.37) + 0.31);
    vec4 om = mix(oa, ob, ab * 0.6);
    rough = mix(om.g, 0.92, 0.2);
    gAO = om.r;`);return t=e(t,`nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));`,`nrm = normalize(mix(nrm, unpackN(texture2D(mossNor, w / mossTile)), mw * 0.85));
    gAO = mix(gAO, texture2D(mossOrm, w / mossTile).r, mw * 0.85);`),t=e(t,`rough = mix(rough, texture2D(stoneRough, w / stoneTile).g, sw);`,`vec4 so = texture2D(stoneRough, w / stoneTile);
    rough = mix(rough, so.g, sw);
    gAO = mix(gAO, so.r, sw);`),`float gAO = 1.0;
`+t})(),Xp=`
  void woodsFloorVerge(vec2 w, out vec3 col, out vec3 nrm, out float rough) {
    float n1 = wNoise(w * 0.06);
    float n2 = wNoise(w * 0.23 + 3.1);
    vec2 r = mat2(0.8, -0.6, 0.6, 0.8) * w;
    vec4 fa = texture2D(floorMap, w / floorTile);
    vec4 fb = texture2D(floorMap, r / (floorTile * 2.37) + 0.31);
    float ab = smoothstep(0.3, 0.7, wNoise(w * 0.11 + 9.0));
    col = mix(fa.rgb, fb.rgb, ab * 0.6);
    nrm = normalize(mix(unpackN(texture2D(floorNor, w / floorTile)), unpackN(texture2D(floorNor, r / (floorTile * 2.37) + 0.31)), ab * 0.6));
    rough = 0.90;
    float mw = smoothstep(0.38, 0.62, n1 * 0.7 + n2 * 0.3);
    col = mix(col, texture2D(mossMap, w / mossTile).rgb * vec3(0.85, 1.0, 0.8), mw * 0.85);
    float sw = stoneMask(w);
    col = mix(col, texture2D(stoneMap, w / stoneTile).rgb * vec3(0.9, 0.92, 0.9), sw);
    nrm = normalize(mix(nrm, unpackN(texture2D(stoneNor, w / stoneTile)), sw));
    rough = mix(rough, 0.86, sw);
    col *= 0.82 + 0.3 * n2;
    // shaded floor under a closed canopy: darker and less saturated than the open-sky scans
    col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
  }
`,Zp=`float gAO = 1.0;
`+Xp.replace(`col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);`,`col = mix(vec3(dot(col, vec3(0.3, 0.55, 0.15))), col, 0.85) * vec3(0.44, 0.45, 0.38);
    gAO = clamp(0.60 + dot(col, vec3(0.3, 0.55, 0.15)) * 1.8, 0.55, 1.0);`),Qp=class{v;world;stream=[];envDone=!1;envP=Promise.resolve();skyDone=!1;groundDone=!1;modelsDone=!1;plantsDone=!1;gone=!1;riverTime={value:0};riverMat=null;v3Tex=[];u3={uAOK:{value:Kp.aoK},uSpK:{value:Kp.groundSpec},uRvRefl:{value:Kp.water.refl},uRvRip:{value:Kp.water.ripple},uRvA0:{value:Kp.water.alpha0}};v3;P;constructor(e,t){this.v=e,this.world=t,this.v3=e.woodsLook===`woods_v3`,this.P=this.v3?{...Gp,...Kp}:Gp}dispose(){this.gone=!0}ready(){return this.envDone&&this.skyDone&&this.groundDone&&this.modelsDone&&this.plantsDone}build(){let e=this.v,t=new W().setRGB(Gp.fog[0],Gp.fog[1],Gp.fog[2],Ue);e.scene.background=t.clone();let n=this.P;e.scene.fog=new zn(t,n.fogDensity),e.renderer.toneMappingExposure=n.exposure,e.sun.color.set(n.sun.color),e.sun.intensity=n.sun.intensity,e.hemi.color.set(n.hemi.sky),e.hemi.groundColor.set(n.hemi.ground),e.hemi.intensity=n.hemi.intensity,this.loadSky(),this.loadEnv(),this.traceStreams(),this.addStreams(),this.addTrees(),this.loadModels(),this.addPlants()}stale(){return this.gone||this.v.world!==this.world}loadSky(){let e=this.v.dome;this.v.skyTex(`${Wp}/sky/woods_sky.jpg`).then(t=>{if(this.stale()||this.v.dome!==e)return;let n=e.material;n.uniforms.skyMap.value=t,n.uniforms.useSky.value=1,n.uniforms.azOff.value=0,this.skyDone=!0}).catch(e=>console.warn(`woods sky`,e))}loadEnv(){let e=this.v,t=t=>{this.stale()||(e.scene.environment=t,this.v3&&(e.scene.environmentIntensity=this.P.envIntensity),this.envDone=!0)};if(this.v3){if(e.woodsEnvHdr)return t(e.woodsEnvHdr);this.envP=new Ep().loadAsync(`${Wp}/sky/woods_env_1k.hdr`).then(n=>{n.mapping=303,e.woodsEnvHdr=e.pmrem.fromEquirectangular(n).texture,n.dispose(),t(e.woodsEnvHdr)}).catch(e=>console.warn(`woods env hdr`,e))}else{if(e.woodsEnv)return t(e.woodsEnv);this.envP=new Rs().loadAsync(`${Wp}/sky/woods_env.jpg`).then(n=>{n.mapping=303,n.colorSpace=He,e.woodsEnv=e.pmrem.fromEquirectangular(n).texture,n.dispose(),t(e.woodsEnv)}).catch(e=>console.warn(`woods env`,e))}}async dress(e){let t=this.v,n=this.v3,r=(e,r)=>t.tex(`${Wp}/${n&&!e.startsWith(`track`)?`v3`:`ground`}/${e}`,r),i=e=>n?`${e}_orm.jpg`:`${e}_rough.jpg`,[a,o,s,c,l,u,d,f,p,m,h,g,_,v,y]=await Promise.all([r(`floor_diff.jpg`,!0),r(`floor_nor.jpg`,!1),r(i(`floor`),!1),r(`mud_diff.jpg`,!0),r(`mud_nor.jpg`,!1),r(`stone_diff.jpg`,!0),r(`stone_nor.jpg`,!1),r(i(`stone`),!1),r(`moss_diff.jpg`,!0),r(`moss_nor.jpg`,!1),r(`bed_diff.jpg`,!0),r(`track_nor.jpg`,!1),r(`track_mask.jpg`,!1),r(`track_tint.jpg`,!1),n?r(`moss_orm.jpg`,!1):Promise.resolve(null)]);if(await this.envP,e!==t.dressGen||this.stale())return;let b=this.P,x={floorMap:{value:a},floorNor:{value:o},floorRough:{value:s},floorTile:{value:b.floorTile},mossMap:{value:p},mossNor:{value:m},mossTile:{value:b.sets.moss},mossOrm:{value:y},stoneMap:{value:u},stoneNor:{value:d},stoneRough:{value:f},stoneTile:{value:b.sets.stone},...n?this.u3:{}},S=`
      uniform sampler2D floorMap; uniform sampler2D floorNor; uniform sampler2D floorRough; uniform float floorTile;
      uniform sampler2D mossMap; uniform sampler2D mossNor; uniform float mossTile;
      uniform sampler2D stoneMap; uniform sampler2D stoneNor; uniform sampler2D stoneRough; uniform float stoneTile;
      varying vec2 vWXZ;
      ${n?`uniform sampler2D mossOrm; uniform float uAOK; uniform float uSpK;`:``}
      ${qp}
      ${n?Yp:Jp}
    `,C=n?`#include <aomap_fragment>
reflectedLight.indirectDiffuse *= mix(1.0, wAO, uAOK); reflectedLight.indirectSpecular *= mix(1.0, wAO, uAOK * 0.6) * uSpK * mix(1.0, 0.45, wWt); reflectedLight.directDiffuse *= mix(1.0, wAO, uAOK * 0.5);`:`#include <aomap_fragment>`,w=e=>{if(!e)return null;let r=e.material;return r.map=a,r.normalMap=o,r.roughnessMap=s,r.roughness=1,r.metalness=0,r.color.setRGB(1,1,1),r.envMap=t.scene.environment,r.envMapIntensity=n?this.P.groundEnv:b.envIntensity,r},T=(e,t=``,n=``)=>{e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>\nvarying vec2 vWXZ;\n${t}`).replace(`#include <begin_vertex>`,`#include <begin_vertex>\nvWXZ = (modelMatrix * vec4(position, 1.0)).xz;\n${n}`)},E=w(t.terrainMesh);E&&(E.onBeforeCompile=e=>{Object.assign(e.uniforms,x),T(e),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>\n${S}\nvec3 wN; float wR;${n?` float wAO = 1.0; float wWt = 0.0;`:``}`).replace(`#include <map_fragment>`,`{ vec3 c; woodsFloor(vWXZ, c, wN, wR); ${n?`wAO = gAO;`:``} diffuseColor.rgb *= c; }`).replace(`#include <aomap_fragment>`,C).replace(`#include <roughnessmap_fragment>`,`float roughnessFactor = wR;`).replace(`#include <normal_fragment_maps>`,`normal = normalize(tbn * wN);`)},E.customProgramCacheKey=()=>n?`woods-v3-floor`:`woods-v2-floor`,E.needsUpdate=!0);let D=t.roadMesh;if(D){this.trackAttributes(D);let e=w(D),t=this.world.length/Math.max(1,Math.round(this.world.length/b.track.length)),r=`
        uniform sampler2D floorMap; uniform sampler2D floorNor; uniform float floorTile;
        uniform sampler2D mossMap; uniform float mossTile;
        uniform sampler2D stoneMap; uniform sampler2D stoneNor; uniform float stoneTile;
        uniform sampler2D mudMap; uniform sampler2D mudNor; uniform float mudTile;
        uniform sampler2D bedMap; uniform float bedTile;
        uniform sampler2D trackNor; uniform sampler2D trackMask; uniform sampler2D trackTint;
        uniform float trackW; uniform float trackL; uniform float halfW;
        varying vec2 vWXZ; varying vec4 vTrack; varying float vMudW;
        ${n?`uniform float uAOK; uniform float uSpK;`:``}
        ${qp}
        ${n?Zp:Xp}
      `;e.onBeforeCompile=e=>{if(Object.assign(e.uniforms,{floorMap:{value:a},floorNor:{value:o},floorTile:{value:b.floorTile},mossMap:{value:p},mossTile:{value:b.sets.moss},stoneMap:{value:u},stoneNor:{value:d},stoneTile:{value:b.sets.stone},mudMap:{value:c},mudNor:{value:l},mudTile:{value:b.sets.mud},bedMap:{value:h},bedTile:{value:b.sets.bed},trackNor:{value:g},trackMask:{value:_},trackTint:{value:v},trackW:{value:b.track.width},trackL:{value:t},halfW:{value:this.world.halfWidth},...n?this.u3:{}}),T(e,`attribute vec4 aTrack;
attribute float aMud;
varying vec4 vTrack;
varying float vMudW;`,`vTrack = aTrack;
vMudW = aMud;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
             ${r}
             vec3 wN; float wR;${n?` float wAO = 1.0; float wWt = 0.0;`:``}`).replace(`#include <map_fragment>`,`{
               vec2 w = vWXZ;
               float lat = vTrack.x;
               vec2 tuv = vec2(clamp(lat / trackW + 0.5, 0.002, 0.998), vTrack.y / trackL);
               vec4 mk = texture2D(trackMask, tuv);
               vec3 tint = texture2D(trackTint, tuv).rgb * 2.0;
               vec3 tn = unpackN(texture2D(trackNor, tuv));
               // macro normal: atlas tangent frame (lateral, along) -> world-xz uv frame
               vec2 L2 = vTrack.zw; vec2 T2 = vec2(-L2.y, L2.x);
               tn = normalize(vec3(tn.x * L2 + tn.y * T2, tn.z));
               float mudW = smoothstep(0.35, 1.0, vMudW + (wNoise(w * 0.35) - 0.5) * 0.5);
               float fordW = 1.0 - smoothstep(0.0, 0.14, abs(vMudW - 0.45));
               float n3 = wNoise(w * 0.13 + 5.0);
               // detail sets (mud roughness derived from albedo; ford cobbles reuse stoneNor to stay <= 14 samplers)
               vec3 mudC = texture2D(mudMap, w / mudTile).rgb;
               vec3 mudN = unpackN(texture2D(mudNor, w / mudTile));
               float mudL = dot(mudC, vec3(0.3, 0.55, 0.15));
               float mudR = clamp(0.76 + mudL * 0.22, 0.78, 0.94);
               vec3 stC = texture2D(stoneMap, w / stoneTile).rgb;
               vec3 stN = unpackN(texture2D(stoneNor, w / stoneTile));
               float dryMix = smoothstep(0.35, 0.65, wNoise(w * 0.09 + 2.0)) * 0.55 + 0.2;
               vec3 dryC = mix(stC * vec3(0.95, 0.9, 0.85), mudC * 1.25, dryMix);
               vec3 dryN = normalize(mix(stN, mudN, dryMix));
               vec3 bedC = texture2D(bedMap, w / bedTile).rgb * 0.7;
               vec3 bedN = unpackN(texture2D(stoneNor, w / bedTile));
               vec3 col = mix(dryC, mudC * 0.85, mudW);
               vec3 dn = normalize(mix(dryN, mudN, mudW));
               float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW);
               col *= tint;
               float rut = mk.g;
               col *= mix(1.0, 0.72, rut * (0.35 + 0.65 * mudW));
               // puddles: flood the basin map to a threshold (lower = more water in the mud zones)
               float thr = mix(0.78, 0.42, mudW) + (n3 - 0.5) * 0.25;
               float water = smoothstep(thr, thr + 0.07, mk.r);
               float wet = max(rut * (0.25 + 0.5 * mudW), smoothstep(thr - 0.2, thr, mk.r) * 0.6);
               // fords: river-stone bed, everything wet, water over the low middle
               col = mix(col, bedC, fordW * 0.75);
               dn = normalize(mix(dn, bedN, fordW * 0.75));
               wet = max(wet, fordW);
               water = max(water, fordW * smoothstep(halfW + 0.4, halfW - 1.2, abs(lat)) * 0.85);
               col *= mix(1.0, 0.62, wet);
               rgh = mix(rgh, 0.35, wet);
               col = mix(col, vec3(0.11, 0.095, 0.07), water * 0.8);
               rgh = mix(rgh, 0.05, water);
               dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9));
               // verge: the forest floor creeps in from the road edge, then takes over
               vec3 fc; vec3 fnrm; float fr;
               woodsFloorVerge(w, fc, fnrm, fr);
               float verge = max(mk.b, smoothstep(halfW + 0.2, halfW + 1.4, abs(lat)));
               verge = max(verge * (1.0 - fordW * 0.6), step(trackW * 0.5 - 0.05, abs(lat)));
               col = mix(col, fc, verge);
               wN = normalize(mix(dn, fnrm, verge));
               wR = mix(rgh, fr, verge);
               diffuseColor.rgb *= col;
             }`).replace(`#include <roughnessmap_fragment>`,`float roughnessFactor = wR;`).replace(`#include <normal_fragment_maps>`,`normal = normalize(tbn * wN);`).replace(`#include <aomap_fragment>`,C),n){let t=(t,n)=>{if(!e.fragmentShader.includes(t))throw Error(`woods v3 track patch: ${t}`);e.fragmentShader=e.fragmentShader.replace(t,n)};t(`float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW);`,`float rgh = mix(mix(0.9, mudR, 0.5), mudR * 0.8, mudW); float stAO = clamp(0.58 + dot(stC, vec3(0.3, 0.55, 0.15)) * 0.65, 0.52, 1.0); float mudAO = clamp(0.52 + mudL * 0.75, 0.48, 1.0); float bdAO = clamp(0.55 + dot(bedC, vec3(0.3, 0.55, 0.15)) * 0.85, 0.50, 1.0); float aoT = mix(mix(stAO, mudAO, dryMix), mudAO, mudW);`),t(`col = mix(col, bedC, fordW * 0.75);`,`col = mix(col, bedC, fordW * 0.75); aoT = mix(aoT, bdAO, fordW * 0.75);`),t(`col = mix(col, vec3(0.11, 0.095, 0.07), water * 0.8);`,`col = mix(col, vec3(0.048, 0.046, 0.026), water * 0.85);`),t(`rgh = mix(rgh, 0.35, wet);`,`rgh = mix(rgh, 0.2, wet);`),t(`dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9));`,`dn = normalize(mix(blendN(tn, dn), vec3(0.0, 0.0, 1.0), water * 0.9)); dn = normalize(dn + water * vec3(wNoise(w * 11.0) - 0.5, wNoise(w * 11.0 + 7.0) - 0.5, 0.0) * 0.08); wWt = water;`),t(`wR = mix(rgh, fr, verge);`,`wR = mix(rgh, fr, verge); wAO = mix(aoT, gAO, verge);`)}},e.customProgramCacheKey=()=>n?`woods-v3-track`:`woods-v2-track`,e.needsUpdate=!0}t.groundReady=!0,this.groundDone=!0}trackAttributes(e){let t=this.world,n=e.geometry;if(n.getAttribute(`aTrack`))return;let r=t.halfWidth+t.shoulder+8,i=Math.max(2,Math.round(r*2/1.05)+1),a=n.getAttribute(`position`),o=a.count/i,s=Object.keys(n.attributes),c={};for(let e of s){let t=n.getAttribute(e),r=new Float32Array((o+1)*i*t.itemSize);r.set(t.array),r.set(t.array.subarray(0,i*t.itemSize),o*i*t.itemSize),c[e]=r}let l=new Float32Array((o+1)*i*4),u=new Float64Array(o+1),d=e=>(a.getX(e*i)+a.getX(e*i+i-1))/2,f=e=>(a.getZ(e*i)+a.getZ(e*i+i-1))/2;for(let e=1;e<=o;e++)u[e]=u[e-1]+Math.hypot(d(e%o)-d(e-1),f(e%o)-f(e-1));let p=t.length/u[o];for(let e=0;e<=o;e++){let t=e%o,n=a.getX(t*i+i-1)-a.getX(t*i),s=a.getZ(t*i+i-1)-a.getZ(t*i),c=Math.hypot(n,s)||1;n/=c,s/=c;for(let t=0;t<i;t++){let a=(e*i+t)*4;l[a]=-r+t/(i-1)*r*2,l[a+1]=u[e]*p,l[a+2]=n,l[a+3]=s}}let m=Array.from(n.getIndex().array),h=(o-1)*i;for(let e=0;e<m.length;e+=3){let t=[m[e],m[e+1],m[e+2]];if(t.some(e=>e>=h))for(let n=0;n<3;n++)t[n]<i&&(m[e+n]=t[n]+o*i)}let g=new Lr;for(let e of s)g.setAttribute(e,new G(c[e],n.getAttribute(e).itemSize));g.setAttribute(`aTrack`,new G(l,4)),g.setIndex(m),e.geometry=g,n.dispose()}traceStreams(){this.stream=jp(this.world)}streamGap(e,t){return Mp(this.stream,e,t)}groundY(e,t){let n=this.world;if(mp(n,e,t).dist<n.halfWidth+n.shoulder+7)return Q(n,e,t);let r=this.v.terrainMesh;if(!r)return Q(n,e,t);let i=r.geometry.getAttribute(`position`),a=i.getX(0),o=i.getZ(0),s=i.getX(1)-a,c=i.getZ(57)-o,l=(e-a)/s,u=(t-o)/c,d=Math.max(0,Math.min(55,Math.floor(l))),f=Math.max(0,Math.min(55,Math.floor(u))),p=l-d,m=u-f,h=(e,t)=>i.getY(t*57+e);return p+m<=1?h(d,f)+(h(d+1,f)-h(d,f))*p+(h(d,f+1)-h(d,f))*m:h(d+1,f+1)+(h(d,f+1)-h(d+1,f+1))*(1-p)+(h(d+1,f)-h(d+1,f+1))*(1-m)}tick(e){this.riverTime.value=e;let t=this.v.scene.environment;t&&this.riverMat&&this.riverMat.envMap!==t&&(this.riverMat.envMap=t,this.riverMat.needsUpdate=!0)}riverMaterial(){let e=new X({color:16777215,roughness:this.v3?.05:.04,metalness:0,transparent:!0,depthWrite:!1,envMapIntensity:this.v3?.55:.75,polygonOffset:!0,polygonOffsetFactor:-4,polygonOffsetUnits:-4});return this.v3&&(e.customProgramCacheKey=()=>`woods-v3-river`),e.onBeforeCompile=e=>{e.uniforms.uTime=this.riverTime,this.v3&&Object.assign(e.uniforms,{uRvRefl:this.u3.uRvRefl,uRvRip:this.u3.uRvRip,uRvA0:this.u3.uRvA0}),e.uniforms.uFogRefl={value:new W().setRGB(Gp.fog[0],Gp.fog[1],Gp.fog[2],Ue)},e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
attribute vec3 aRiver;
attribute float aMask;
varying vec3 vRiver;
varying float vMask;
varying vec3 vRPos;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vRiver = aRiver; vMask = aMask; vRPos = (modelMatrix * vec4(transformed, 1.0)).xyz;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
uniform float uTime;
uniform vec3 uFogRefl;
${this.v3?`uniform float uRvRefl; uniform float uRvRip; uniform float uRvA0;`:``}
varying vec3 vRiver;
varying float vMask;
varying vec3 vRPos;
float rvh(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float rvn(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
  return mix(mix(rvh(i), rvh(i + vec2(1.0, 0.0)), u.x), mix(rvh(i + vec2(0.0, 1.0)), rvh(i + vec2(1.0, 1.0)), u.x), u.y);
}
// q = (along the flow, across it): crests lie across the flow and drift downstream, small ones faster
float rvRip(vec2 q) {
  return rvn(vec2(q.x * 2.2 - uTime * 1.6, q.y * 0.7)) * 0.5 + rvn(vec2(q.x * 5.5 - uTime * 2.7, q.y * 1.6 + 3.7)) * 0.32
       + rvn(vec2(q.x * 12.0 - uTime * 4.2, q.y * 4.0 - 1.3)) * 0.18;
}`).replace(`#include <color_fragment>`,`#include <color_fragment>
  float rDep = vRiver.z;
  float rFres = 0.0;
  diffuseColor.rgb = ${this.v3?`mix(vec3(0.05, 0.052, 0.024), vec3(0.006, 0.014, 0.008), smoothstep(0.0, 0.45, rDep))`:`mix(vec3(0.09, 0.1, 0.07), vec3(0.018, 0.028, 0.024), smoothstep(0.0, 0.25, rDep))`};`).replace(`#include <emissivemap_fragment>`,`#include <emissivemap_fragment>
  // the mirrored forest is seen through the same haze as the forest itself: the env probe is un-hazed, so grazing
  // reflections are pulled towards the fog colour
  totalEmissiveRadiance += uFogRefl * rFres * ${this.v3?`0.07`:`0.2`};`).replace(`#include <aomap_fragment>`,this.v3?`#include <aomap_fragment>
reflectedLight.indirectSpecular *= uRvRefl;`:`#include <aomap_fragment>`).replace(`#include <normal_fragment_maps>`,`#include <normal_fragment_maps>
  {
    vec2 fd = normalize(vRiver.xy + vec2(1e-5, 0.0));
    vec2 fpp = vec2(-fd.y, fd.x);
    vec2 q = vec2(dot(vRPos.xz, fd), dot(vRPos.xz, fpp));
    float e = 0.05;
    float h0 = rvRip(q);
    vec2 g = vec2(rvRip(q + vec2(e, 0.0)) - h0, rvRip(q + vec2(0.0, e)) - h0) / e * ${this.v3?`uRvRip`:`0.03`};
    vec2 gw = fd * g.x + fpp * g.y;
    normal = normalize((viewMatrix * vec4(normalize(vec3(-gw.x, 1.0, -gw.y)), 0.0)).xyz);
    float fres = pow(1.0 - clamp(dot(normal, normalize(vViewPosition)), 0.0, 1.0), ${this.v3?`7.0`:`5.0`});
    rFres = fres;
    float body = ${this.v3?`uRvA0 + (0.97 - uRvA0) * smoothstep(0.02, 0.35, rDep)`:`0.55 + 0.37 * smoothstep(0.02, 0.2, rDep)`};
    // thin foam lines drawn out along the flow where it runs over the shallow lip
    float foam = smoothstep(0.82, 0.95, rvn(vec2(q.x * 0.3 - uTime * 0.9, q.y * 5.0))) * (1.0 - smoothstep(0.03, 0.09, rDep));
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.42, 0.42, 0.39), foam * ${this.v3?`0.22`:`0.4`});
    diffuseColor.a = vMask * clamp(max(mix(body, 1.0, fres), foam * 0.5), 0.0, 1.0);
  }`)},e}addStreams(){let e=this.v,t=this.world,n=new X({color:this.v3?4274479:6182474,roughness:.42,metalness:0,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-2}),r=new $o({color:16777215,vertexColors:!0,transparent:!0,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:-1,polygonOffsetUnits:-1}),i=this.riverMaterial();this.riverMat=i;let a=this.v3?`v3`:`ground`;Promise.all([e.tex(`${Wp}/${a}/bed_diff.jpg`,!0),e.tex(`${Wp}/${a}/bed_nor.jpg`,!1)]).then(([e,t])=>{n.map=e,n.normalMap=t,n.needsUpdate=!0});let o=Lp(t,this.stream,(e,n)=>Q(t,e,n));this.stream.forEach((t,a)=>{let s=o[a],c=[],l=[],u=0,d=[];for(let e=0;e<t.length;e++){let n=t[e],r=t[Math.max(0,e-1)],i=t[Math.min(t.length-1,e+1)],a=Math.hypot(i.x-r.x,i.z-r.z)||1;c.push([(i.x-r.x)/a,(i.z-r.z)/a]),e>0&&(u+=Math.hypot(n.x-t[e-1].x,n.z-t[e-1].z)),d.push(u),l.push(s?(n.x-s.x)*s.lx+(n.z-s.z)*s.lz:1e9)}let f=s?.flow??1,p=(n,r,i,a,o,s)=>{let l=[],u=[],f=[],p=[],m=i.length;for(let e=0;e<t.length;e++){if(!o(e)&&!o(e-1))continue;let n=t[e],[r,s]=c[e];for(let t of i){let i=n.x-s*n.hw*t,o=n.z+r*n.hw*t;l.push(i,this.groundY(i,o)+a,o),u.push(t*n.hw/2.9,d[e]/2.9)}p.push(e)}for(let e=0;e<p.length-1;e++)if(p[e+1]===p[e]+1&&o(p[e]))for(let t=0;t<m-1;t++){let n=e*m+t;f.push(n,n+1,n+m,n+1,n+m+1,n+m)}if(!f.length)return;let h=new Lr;h.setAttribute(`position`,new K(l,3)),h.setAttribute(`uv`,new K(u,2)),h.setIndex(f),h.computeVertexNormals(),s?.(h,p);let g=new q(h,r);return g.receiveShadow=r!==this.riverMat,g.name=n,e.stage.add(g),g},m=()=>!0,h=[-1.8,-1.3,-.9,0,.9,1.3,1.8],g=[0,.75,.85,.85,.85,.75,0];p(`woods-streambank`,r,h,.025,m,(e,t)=>{let n=[];for(let e=0;e<t.length;e++)for(let e of g)n.push(.05,.04,.03,e);e.setAttribute(`color`,new K(n,4))}),p(`woods-streambed`,n,[-1,-.5,0,.5,1],.035,m);let _=e=>e>=0&&e<t.length&&Math.abs(l[e])>=(s?s.lat-.5:0),v=[-.85,-.64,-.42,0,.42,.64,.85];p(`woods-water`,i,v,.06,_,(e,n)=>{let r=[],i=[];for(let e of n){let[n,a]=c[e],o=Math.sign(l[e+1<t.length?e+1:e]-l[e-1>=0?e-1:e])||1;for(let e of v){let t=Math.abs(e)/.85;r.push(n*o*f,a*o*f,.03+.17*(1-t*t)),i.push(1-Nt.smoothstep(t,.55,1))}}e.setAttribute(`aRiver`,new K(r,3)),e.setAttribute(`aMask`,new K(i,1))}),s&&this.addFordWater(s,t,i)});let s=Rp(t,this.stream),c=new Io(.5,1),l=c.getAttribute(`position`);for(let e=0;e<l.count;e++){let t=.82+.3*kp(l.getX(e)*4.1+3,l.getZ(e)*4.1+l.getY(e)*2.3);l.setXYZ(e,l.getX(e)*t,Math.max(l.getY(e),-.2)*t,l.getZ(e)*t)}c.computeVertexNormals();let u=new X({color:7169885,roughness:.38,metalness:0});e.tex(`${Wp}/${a}/bed_diff.jpg`,!0).then(e=>{u.map=e,u.needsUpdate=!0}),this.instanced(`woods-pebbles`,c,u,s.map(e=>this.place(e)))}addFordWater(e,t,n){let r=.5,i=Math.round((e.a1-e.a0)/r)+1,a=Math.round(2*e.lat/r)+1,o=[],s=[],c=[],l=[];for(let n=0;n<i;n++)for(let i=0;i<a;i++){let a=e.a0+n*r,l=-e.lat+i*r,u=e.x+e.tx*a+e.lx*l,d=e.z+e.tz*a+e.lz*l,f=this.groundY(u,d),p=1/0;for(let e of t)p=Math.min(p,Math.hypot(u-e.x,d-e.z)/(.85*e.hw));let m=1-Nt.smoothstep(p,.55,1),h=Nt.smoothstep(e.level-f,0,.04),g=m>0?Math.max(e.level,f+.06):e.level;o.push(u,g,d),s.push(e.lx*e.flow,e.lz*e.flow,Math.max(e.level-f,.04));let _=Nt.smoothstep(a-e.a0,0,2.5)*Nt.smoothstep(e.a1-a,0,2.5);c.push(Math.max(m,h*_)*(1-Nt.smoothstep(Math.abs(l),e.lat-1,e.lat)))}for(let e=0;e<i-1;e++)for(let t=0;t<a-1;t++){let n=e*a+t;c[n]+c[n+1]+c[n+a]+c[n+a+1]<=0||l.push(n,n+a,n+1,n+1,n+a,n+a+1)}let u=new Lr;u.setAttribute(`position`,new K(o,3)),u.setAttribute(`aRiver`,new K(s,3)),u.setAttribute(`aMask`,new K(c,1)),u.setIndex(l),u.computeVertexNormals();let d=u.getAttribute(`normal`);for(let e=0;e<d.count;e++)d.setXYZ(e,0,1,0);let f=new q(u,n);f.name=`woods-fordwater`,this.v.stage.add(f)}spots(e,t,n,r,i,a){return Np(this.world,this.stream,e,t,n,r,i,a)}addTrees(){let e=this.v,t=this.world,r=Vp(this.v3),i=new X({color:7035464,roughness:.95}),a=new es({depthPacking:Ve,alphaTest:.42,side:2});Promise.all([e.tex(`${Wp}/trees/fir_branch_diff.jpg`,!0),e.tex(`${Wp}/trees/fir_branch_alpha.jpg`,!1)]).then(([e,t])=>{for(let r of[e,t])r.wrapS=n,r.wrapT=n,r.anisotropy=4;r.map=e,r.alphaMap=t,r.needsUpdate=!0,a.alphaMap=t,a.needsUpdate=!0});let o=Pp(t,this.stream),s=zp.map((e,t)=>Bp(t));for(let t of s)e.keepGeo.add(t);let c=zp.map(()=>[]),l=[];for(let e of o){let t=this.groundY(e.x,e.z),n=this.v3?e.tint.map(e=>.93+(e-.93)*.4):e.tint,r=new W().setRGB(n[0],n[1],n[2],He).getHex();c[e.variant].push({x:e.x,y:t+e.crownY,z:e.z,s:e.crownH,ry:e.ry,tint:r}),e.trunk&&l.push({x:e.x,y:t,z:e.z,...e.trunk})}c.forEach((e,t)=>{let n=this.instanced(`woods-fir-${t}`,s[t],[r,i],e);n&&(n.customDepthMaterial=a)});let u=new Y(.85,1.15,1,9,1,!0);u.translate(0,.5,0);let d=u.getAttribute(`uv`);for(let e=0;e<d.count;e++)d.setXY(e,d.getX(e)*2,d.getY(e)*6);let f=new X({color:12103844,roughness:.95});Promise.all([e.tex(`/assets/ground/bark_diff.jpg`,!0),e.tex(`/assets/ground/bark_nor.jpg`,!1)]).then(([e,t])=>{f.map=e,f.normalMap=t,f.needsUpdate=!0,i.map=e,i.needsUpdate=!0}),this.v3&&(f.customProgramCacheKey=()=>`woods-v3-bark`,f.onBeforeCompile=e=>{e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
varying float vFoot;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vFoot = position.y * length(instanceMatrix[1].xyz);`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>\nvarying float vFoot;\n${qp}`).replace(`#include <map_fragment>`,`#include <map_fragment>
  {
    float low = 1.0 - smoothstep(0.0, 2.2, vFoot);
    float mn = wNoise(vec2(vMapUv.x * 5.0, vFoot * 1.7)) * 0.65 + wNoise(vec2(vMapUv.x * 17.0, vFoot * 6.0)) * 0.35;
    float moss = low * smoothstep(0.35, 0.75, mn);
    diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(0.62, 0.8, 0.42), moss * 0.85);
    diffuseColor.rgb *= mix(0.55, 1.0, smoothstep(0.0, 0.7, vFoot)) * (0.85 + 0.3 * wNoise(vec2(vMapUv.x * 3.0, vFoot * 0.35)));
  }`)});let p=new Ii(u,f,l.length);p.castShadow=!0,p.receiveShadow=!0;let m=new jn;l.forEach((e,t)=>{m.position.set(e.x,e.y-.2,e.z),m.rotation.set(e.tiltX,e.ry,e.tiltZ),m.scale.set(e.r,e.h,e.r),m.updateMatrix(),p.setMatrixAt(t,m.matrix)}),p.instanceMatrix.needsUpdate=!0,p.name=`woods-trunk`,e.stage.add(p),e.keepGeo.add(u),this.v3&&this.addContactAO(l.map(e=>({x:e.x,y:e.y,z:e.z,r:e.r*3.2})))}addContactAO(e){if(!e.length)return;let t=document.createElement(`canvas`);t.width=t.height=64;let n=t.getContext(`2d`),r=n.createRadialGradient(32,32,0,32,32,32);r.addColorStop(0,`rgba(0,0,0,0.62)`),r.addColorStop(.45,`rgba(0,0,0,0.3)`),r.addColorStop(1,`rgba(0,0,0,0)`),n.fillStyle=r,n.fillRect(0,0,64,64);let i=new $r({map:new da(t),transparent:!0,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:-4,polygonOffsetUnits:-4}),a=new zo(2,2);a.rotateX(-Math.PI/2);let o=new Ii(a,i,e.length),s=new jn;e.forEach((e,t)=>{s.position.set(e.x,e.y+.05,e.z),s.scale.set(e.r,1,e.r),s.updateMatrix(),o.setMatrixAt(t,s.matrix)}),o.instanceMatrix.needsUpdate=!0,o.name=`woods-contact-ao`,o.renderOrder=1,o.frustumCulled=!1,this.v.stage.add(o),this.v.keepGeo.add(a)}instanced(e,t,n,r){if(!r.length)return null;let i=new Ii(t,n,r.length);i.name=e,i.castShadow=!0,i.receiveShadow=!0;let a=new jn,o=new W;return r.forEach((e,t)=>{a.position.set(e.x,e.y,e.z),a.rotation.set(0,e.ry,0),a.scale.set(e.s*(e.wide??1),e.s*(e.flat??1),e.s*(e.deep??1)),a.updateMatrix(),i.setMatrixAt(t,a.matrix),o.setHex(e.tint??16777215),i.setColorAt(t,o)}),i.instanceMatrix.needsUpdate=!0,i.instanceColor&&(i.instanceColor.needsUpdate=!0),this.v.stage.add(i),i}loadModels(){let e=this.v,t=[`dead_tree_trunk`,`dead_tree_trunk_02`,`tree_stump_01`,`rock_moss_set_01`,`dry_branches_medium_01`];if(!e.woodsModels){let n=new Kd;e.woodsModels=Promise.all(t.map(t=>n.loadAsync(`${Wp}/models/${t}.glb`).then(n=>{let r=[];return n.scene.updateMatrixWorld(!0),n.scene.traverse(n=>{if(!n.isMesh)return;let i=n.geometry.clone();i.applyMatrix4(n.matrixWorld),i.computeBoundingBox();let a=i.boundingBox,o=a.getCenter(new V);i.translate(-o.x,-a.min.y,-o.z),i.computeBoundingBox();let s=i.boundingBox.getSize(new V);e.keepGeo.add(i),e.keepMat.add(n.material),this.v3&&this.upgradeModelMaterial(t,n.material),r.push({geo:i,mat:n.material,size:s})}),[t,r]}))).then(e=>new Map(e))}e.woodsModels.then(e=>{this.stale()||(this.placeModels(e),this.v3?Promise.all(this.v3Tex).then(()=>this.modelsDone=!0):this.modelsDone=!0)}).catch(e=>console.warn(`woods models`,e))}upgradeModelMaterial(e,n){let r=(n,r)=>new Rs().loadAsync(`${Wp}/v3/models/${e}_${n}.jpg`).then(e=>(e.flipY=!1,e.wrapS=t,e.wrapT=t,e.colorSpace=r?He:``,e.anisotropy=8,e)),i=Promise.all([r(`diff`,!0),r(`nor`,!1),r(`arm`,!1)]).then(([e,t,r])=>{n.map=e,n.normalMap=t,n.roughnessMap=r,n.metalnessMap=null,n.metalness=0,n.aoMap=r,n.aoMapIntensity=.9,n.envMapIntensity=1,n.needsUpdate=!0}).catch(t=>console.warn(`woods v3 model textures`,e,t));this.v3Tex.push(i)}placeModels(e){let t=this.world,n=e.get(`dead_tree_trunk`)?.[0],r=Fp(t,this.stream,(e,n)=>Q(t,e,n),{logA:n?{x:n.size.x,y:n.size.y,z:n.size.z}:null,rockParts:(e.get(`rock_moss_set_01`)??[]).map(e=>({y:e.size.y})),branchParts:(e.get(`dry_branches_medium_01`)??[]).length});for(let[t,n]of Object.entries(r)){let r=t===`dead_tree_trunk_phys`?`dead_tree_trunk`:t;n.forEach((n,i)=>{let a=e.get(r)?.[i];a&&n&&this.instanced(`woods-${r}-${i}`,a.geo,a.mat,n.map(e=>this.place(e,t.startsWith(`dead_tree_trunk`)&&!e.exact?15790320:void 0)))})}}place(e,t){let n=e.exact?e.yOff:this.groundY(e.x,e.z)+e.yOff,r=e.tint?new W().setRGB(e.tint[0],e.tint[1],e.tint[2]).getHex():t;return{x:e.x,y:n,z:e.z,s:e.s,ry:e.ry,wide:e.wide,flat:e.flat,deep:e.deep,tint:r}}addPlants(){let e=this.v,t=this.world;if(!(e.fernGeo&&e.fernMat&&(e.bushGeo||e.shrubGeo)))return;let n=[];e.stage.traverse(e=>{e.name.startsWith(`woods-plant`)&&n.push(e)});for(let e of n)e.parent?.remove(e);let r=e.bushGeo??e.shrubGeo,i=e.bushMat??e.shrubMat,a=!!(e.shrubGeo&&e.shrubMat&&e.bushGeo),o=Ip(t,this.stream,(e,n)=>Q(t,e,n),a);this.instanced(`woods-plant-bush-phys`,r,i,o.phys.map(e=>this.place(e))),this.instanced(`woods-plant-fern`,e.fernGeo,e.fernMat,o.ferns.map(e=>this.place(e))),this.instanced(`woods-plant-bush`,r,i,o.shrubs.map(e=>this.place(e,14213320))),a&&this.instanced(`woods-plant-shrub`,e.shrubGeo,e.shrubMat,o.extra.map(e=>this.place(e))),this.plantsDone=!0}},$p=new V;function em(e,t,n,r,i,a){let o=2*Math.PI*i/4,s=Math.max(a-2*i,0),c=Math.PI/4;$p.copy(t),$p[r]=0,$p.normalize();let l=.5*o/(o+s),u=1-$p.angleTo(e)/c;return Math.sign($p[n])===1?u*l:s/(o+s)+l+l*(1-u)}var tm=class e extends J{constructor(e=1,t=1,n=1,r=2,i=.1){let a=r*2+1;if(i=Math.min(e/2,t/2,n/2,i),super(1,1,1,a,a,a),this.type=`RoundedBoxGeometry`,this.parameters={width:e,height:t,depth:n,segments:r,radius:i},a===1)return;let o=this.toNonIndexed();this.index=null,this.attributes.position=o.attributes.position,this.attributes.normal=o.attributes.normal,this.attributes.uv=o.attributes.uv;let s=new V,c=new V,l=new V(e,t,n).divideScalar(2).subScalar(i),u=this.attributes.position.array,d=this.attributes.normal.array,f=this.attributes.uv.array,p=u.length/6,m=new V,h=.5/a;for(let r=0,a=0;r<u.length;r+=3,a+=2)switch(s.fromArray(u,r),c.copy(s),c.x-=Math.sign(c.x)*h,c.y-=Math.sign(c.y)*h,c.z-=Math.sign(c.z)*h,c.normalize(),u[r+0]=l.x*Math.sign(s.x)+c.x*i,u[r+1]=l.y*Math.sign(s.y)+c.y*i,u[r+2]=l.z*Math.sign(s.z)+c.z*i,d[r+0]=c.x,d[r+1]=c.y,d[r+2]=c.z,Math.floor(r/p)){case 0:m.set(1,0,0),f[a+0]=em(m,c,`z`,`y`,i,n),f[a+1]=1-em(m,c,`y`,`z`,i,t);break;case 1:m.set(-1,0,0),f[a+0]=1-em(m,c,`z`,`y`,i,n),f[a+1]=1-em(m,c,`y`,`z`,i,t);break;case 2:m.set(0,1,0),f[a+0]=1-em(m,c,`x`,`z`,i,e),f[a+1]=em(m,c,`z`,`x`,i,n);break;case 3:m.set(0,-1,0),f[a+0]=1-em(m,c,`x`,`z`,i,e),f[a+1]=1-em(m,c,`z`,`x`,i,n);break;case 4:m.set(0,0,1),f[a+0]=1-em(m,c,`x`,`y`,i,e),f[a+1]=1-em(m,c,`y`,`x`,i,t);break;case 5:m.set(0,0,-1),f[a+0]=em(m,c,`x`,`y`,i,e),f[a+1]=1-em(m,c,`y`,`x`,i,t)}}static fromJSON(t){return new e(t.width,t.height,t.depth,t.segments,t.radius)}},nm=`suv_v4`;function rm(){try{let e=new URLSearchParams(window.location.search).get(`suvlook`);if(e==="default"||e===`suv_v2`||e===`suv_v3`||e===`suv_v4`)return e}catch{}return nm}var im={front:-2.31,rear:2.31,axleF:-1.4,axleR:1.4,wheelR:.38,arch:.47,halfW:.93,track:1.6};function am(){let e=new Ja;return e.moveTo(-2.29,.36),e.lineTo(-2.33,.5),e.quadraticCurveTo(-2.36,.68,-2.31,.8),e.quadraticCurveTo(-2.27,.92,-2.12,.94),e.lineTo(-1.6,.98),e.lineTo(-.98,1.01),e.lineTo(1.9,1.07),e.quadraticCurveTo(2.24,1.07,2.3,.98),e.lineTo(2.33,.62),e.quadraticCurveTo(2.33,.42,2.24,.36),e.lineTo(im.axleR+im.arch,.36),e.absarc(im.axleR,.36,im.arch,0,Math.PI,!1),e.lineTo(im.axleF+im.arch,.36),e.absarc(im.axleF,.36,im.arch,0,Math.PI,!1),e.lineTo(-2.29,.36),e}function om(){let e=new Ja;return e.moveTo(-1,.99),e.lineTo(-.3,1.64),e.quadraticCurveTo(-.15,1.7,.1,1.71),e.lineTo(1.6,1.71),e.quadraticCurveTo(1.86,1.7,1.93,1.6),e.lineTo(2.12,1.08),e.lineTo(2,1.04),e.lineTo(-1,.99),e}function sm(e,t,n){let r=new No(e,{depth:t-2*n,bevelEnabled:!0,bevelThickness:n,bevelSize:n*.8,bevelOffset:-n*.8,bevelSegments:4,curveSegments:20});return r.translate(0,0,-(t-2*n)/2),r.rotateY(-Math.PI/2),r}function $(e,t,n,r,i,a,o,s){let c=new q(new tm(e,t,n,3,Math.min(r,e/2-.001,t/2-.001,n/2-.001)),i);return c.position.set(a,o,s),c}function cm(e){let t=new U,n=im.wheelR,r=.118,i=new Lo([[.235,-.118*.82],[.3,-.118],[n-.03,-.118*.98],[n-.008,-.118*.86],[n,-.118*.7],[n,-.052],[n-.012,-.048],[n-.012,-.036],[n,-.032],[n,-.008],[n-.012,-.004],[n-.012,.004],[n,.008],[n,.032],[n-.012,.036],[n-.012,.048],[n,.052],[n,r*.7],[n-.008,r*.86],[n-.03,r*.98],[.3,r],[.235,r*.82]].map(([e,t])=>new B(e,t)),48);i.rotateZ(Math.PI/2),t.add(new q(i,e.tyre));let a=new Ii(new J(.044,.016,.052),e.tyre,64),o=new Ii(new J(.012,.05,.016),new X({color:5592922,roughness:.8}),12),s=new H,c=new Pt,l=new V(1,0,0);for(let e=0;e<64;e++){let t=e%2,r=(Math.floor(e/2)+t*.5)/32*Math.PI*2;c.setFromAxisAngle(l,r),s.compose(new V(t?.03:-.03,Math.cos(r)*(n+.004),Math.sin(r)*(n+.004)),c,new V(1,1,1)),a.setMatrixAt(e,s)}for(let e=0;e<12;e++){let t=e/12*Math.PI*2;c.setFromAxisAngle(l,t),s.compose(new V(r*.97,Math.cos(t)*.3,Math.sin(t)*.3),c,new V(1,1,1)),o.setMatrixAt(e,s)}t.add(a,o);let u=new q(new Y(.17,.17,.03,28),e.disc);u.rotation.z=Math.PI/2,u.position.x=-.03,t.add(u);let d=new q(new Y(.236,.236,.2,32,1,!0),e.disc);d.rotation.z=Math.PI/2,t.add(d);let f=new Ja;f.absarc(0,0,.232,0,Math.PI*2,!1);for(let e=0;e<5;e++){let t=e/5*Math.PI*2+.2,n=t+Math.PI*2/5-.4,r=new qa;r.absarc(0,0,.19,t,n,!1),r.absarc(0,0,.085,n-.08,t+.08,!0),f.holes.push(r)}let p=new No(f,{depth:.025,bevelEnabled:!0,bevelThickness:.008,bevelSize:.006,bevelSegments:2,curveSegments:24});p.rotateY(Math.PI/2);let m=new q(p,e.rim);m.position.x=.075,t.add(m);let h=new q(new Y(.045,.05,.03,16),e.hub);return h.rotation.z=Math.PI/2,h.position.x=.105,t.add(h),t}function lm(e,t){e.updateMatrixWorld(!0);let n=new V;e.traverse(e=>{let r=e;if(!r.isMesh||r.isInstancedMesh)return;let i=r.geometry,a=i.getAttribute(`position`),o=new Float32Array(a.count*4);for(let e=0;e<a.count;e++)n.fromBufferAttribute(a,e),t===0&&n.applyMatrix4(r.matrixWorld),o.set([n.x,n.y,n.z,t],e*4);i.setAttribute(`aDirt`,new G(o,4))})}function um(e){e.onBeforeCompile=e=>{e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
attribute vec4 aDirt;
varying vec4 vDirt;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vDirt = aDirt;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
varying vec4 vDirt;
float dirtAmt = 0.0;
float dh(vec3 p) { return fract(sin(dot(p, vec3(127.1, 311.7, 74.7))) * 43758.5453); }
float dn(vec3 p) {
  vec3 i = floor(p); vec3 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(mix(dh(i), dh(i + vec3(1, 0, 0)), f.x), mix(dh(i + vec3(0, 1, 0)), dh(i + vec3(1, 1, 0)), f.x), f.y),
             mix(mix(dh(i + vec3(0, 0, 1)), dh(i + vec3(1, 0, 1)), f.x), mix(dh(i + vec3(0, 1, 1)), dh(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}`).replace(`#include <color_fragment>`,`#include <color_fragment>
  {
    vec3 p = vDirt.xyz;
    float wheel = step(0.5, vDirt.w);
    float n = dn(p * 7.0) * 0.5 + dn(p * 19.0) * 0.3 + dn(p * 53.0) * 0.2;
    float low = mix(smoothstep(1.25, 0.25, p.y), 0.9, wheel);
    float rear = 0.82 + 0.3 * smoothstep(-1.0, 2.2, p.z) * (1.0 - wheel);
    float mud = smoothstep(0.08, 0.5, clamp(low * rear * 1.6 - n * 0.9, 0.0, 1.0));
    float dust = (0.25 + 0.2 * n) * mix(smoothstep(0.35, 1.6, p.y), 0.8, wheel);
    vec3 mudC = mix(vec3(0.1, 0.062, 0.036), vec3(0.24, 0.16, 0.095), n);
    diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.36, 0.28, 0.2), dust * 0.55);
    diffuseColor.rgb = mix(diffuseColor.rgb, mudC, mud);
    dirtAmt = clamp(mud + dust * 0.35, 0.0, 1.0);
  }`).replace(`#include <roughnessmap_fragment>`,`#include <roughnessmap_fragment>
roughnessFactor = mix(roughnessFactor, 0.93, dirtAmt);`).replace(`#include <metalnessmap_fragment>`,`#include <metalnessmap_fragment>
metalnessFactor *= 1.0 - dirtAmt;`).replace(`#include <lights_physical_fragment>`,`#include <lights_physical_fragment>
#ifdef USE_CLEARCOAT
  material.clearcoat *= 1.0 - dirtAmt;
#endif`)},e.customProgramCacheKey=()=>`suv-v3-dirt`,e.needsUpdate=!0}function dm(e=im.track,t=im.axleF,n=im.axleR){let r=document.createElement(`canvas`);r.width=128,r.height=256;let i=r.getContext(`2d`),a=128/2.8,o=256/5.6,s=(e,t,n,r,s)=>{i.save(),i.translate(64+e*a,128+t*o),i.scale(n*a,r*o);let c=i.createRadialGradient(0,0,0,0,0,1);c.addColorStop(0,`rgba(0,0,0,${s})`),c.addColorStop(.55,`rgba(0,0,0,${s*.5})`),c.addColorStop(1,`rgba(0,0,0,0)`),i.fillStyle=c,i.fillRect(-1,-1,2,2),i.restore()};s(0,0,1.4,2.7,.5);for(let r of[-1,1])for(let i of[t,n])s(e/2*r,i,.5,.75,.55);let c=new da(r);c.colorSpace=He;let l=new $r({map:c,transparent:!0,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:-4,polygonOffsetUnits:-4}),u=new zo(2.8,5.6);u.rotateX(-Math.PI/2);let d=new q(u,l);return d.position.y=.04,d.renderOrder=1,d.name=`suv-contact-shadow`,d}var fm={axleF:-1.4,axleR:1.4,wheelR:.44,track:1.72,sill:.56,arch:.47,belt:1.16,roof:1.92};function pm(){let e=new Ja,t=fm.sill;return e.moveTo(-1.96,t),e.lineTo(-2,.7),e.lineTo(-2,1),e.quadraticCurveTo(-2,1.09,-1.92,1.1),e.lineTo(-1.5,1.125),e.lineTo(-1.1,1.155),e.lineTo(-.98,fm.belt),e.lineTo(2.2,fm.belt),e.quadraticCurveTo(2.3,fm.belt,2.32,1.06),e.lineTo(2.34,.7),e.lineTo(2.28,t),e.lineTo(fm.axleR+fm.arch,t),e.absarc(fm.axleR,t,fm.arch,0,Math.PI,!1),e.lineTo(fm.axleF+fm.arch,t),e.absarc(fm.axleF,t,fm.arch,0,Math.PI,!1),e.lineTo(-1.96,t),e}function mm(){let e=new Ja;return e.moveTo(-.98,fm.belt-.01),e.lineTo(-.62,1.9),e.lineTo(2.08,1.9),e.lineTo(2.14,fm.belt-.01),e}function hm(e,t,n,r,i=10){let a=new V(...e),o=new V(...t),s=new q(new Y(n,n,a.distanceTo(o),i),r);return s.position.copy(a).add(o).multiplyScalar(.5),s.quaternion.setFromUnitVectors(new V(0,1,0),o.clone().sub(a).normalize()),s}function gm(e){let t=new U,n=fm.wheelR,r=.15,i=n-.034,a=new Lo([[.235,-.105],[.27,-.147],[.34,-.159],[i-.03,-.15],[i,-.126],[i+.006,-.09],[i+.006,r*.6],[i,r*.84],[i-.03,r*1],[.34,r*1.06],[.27,r*.98],[.235,r*.7]].map(([e,t])=>new B(e,t)),56);a.rotateZ(Math.PI/2),t.add(new q(a,e.tyre));let o=new H,s=new Pt,c=new V(1,0,0),l=new V(1,1,1),u=[-.085,0,.085],d=new Ii(new J(.066,.04,.078),e.tyre,30*u.length),f=0;u.forEach((e,t)=>{for(let n=0;n<30;n++){let r=(n+t%2*.5)/30*Math.PI*2;s.setFromAxisAngle(c,r),o.compose(new V(e,Math.cos(r)*(i+.012),Math.sin(r)*(i+.012)),s,l),d.setMatrixAt(f++,o)}});let p=new Ii(new J(.05,.075,.062),e.tyre,60);f=0;for(let e of[-1,1])for(let t=0;t<30;t++){let i=(t+(e>0?.5:0))/30*Math.PI*2;s.setFromAxisAngle(c,i),o.compose(new V(r*.86*e,Math.cos(i)*(n-.034),Math.sin(i)*(n-.034)),s,l),p.setMatrixAt(f++,o)}t.add(d,p);let m=new q(new Y(.236,.236,.26,36,1,!0),e.disc);m.rotation.z=Math.PI/2,t.add(m);let h=new q(new Y(.18,.18,.03,28),e.disc);h.rotation.z=Math.PI/2,h.position.x=-.04,t.add(h);let g=new q(new Y(.222,.222,.026,40),e.rim);g.rotation.z=Math.PI/2,g.position.x=.07,t.add(g);let _=new q(new Vo(.236,.022,10,48),e.rim);_.rotation.y=Math.PI/2,_.position.x=.12,t.add(_);let v=new Ii(new Y(.0125,.0125,.026,8),e.bolt,24);for(let e=0;e<24;e++){let t=e/24*Math.PI*2;s.setFromAxisAngle(new V(0,0,1),Math.PI/2),o.compose(new V(.138,Math.cos(t)*.236,Math.sin(t)*.236),s,l),v.setMatrixAt(e,o)}t.add(v);for(let n=0;n<6;n++){let r=n/6*Math.PI*2,i=new q(new Y(.014,.014,.03,6),e.bolt);i.rotation.z=Math.PI/2,i.position.set(.1,Math.cos(r)*.09,Math.sin(r)*.09),t.add(i)}let y=new q(new Y(.06,.066,.04,20),e.hub);return y.rotation.z=Math.PI/2,y.position.x=.1,t.add(y),t}function _m(e){let t=new U,n=new Qo({color:e,metalness:.55,roughness:.32,clearcoat:1,clearcoatRoughness:.06}),r=new X({color:1513498,roughness:.78,metalness:0}),i=new Qo({color:855568,roughness:.25,metalness:.2,clearcoat:.6}),a=new Qo({color:988184,roughness:.04,metalness:.1,clearcoat:1,clearcoatRoughness:.02,reflectivity:.6}),o=new X({color:14211806,roughness:.12,metalness:1}),s=new Qo({color:13226712,roughness:.05,metalness:.85,clearcoat:1}),c=new X({color:16777215,emissive:16054015,emissiveIntensity:1.4}),l=new X({color:13137944,roughness:.3,emissive:2757636}),u=new X({color:6949384,roughness:.18,metalness:.1,emissive:1705220,emissiveIntensity:.35}),d=new X({color:15263454,roughness:.5}),f=new X({color:1710619,roughness:.92,metalness:0}),p=new X({color:9212052,roughness:.42,metalness:.85}),m=new X({color:3355962,roughness:.6,metalness:.7}),h=new X({color:1381914,roughness:.5,metalness:.8}),g=new X({color:7172469,roughness:.5,metalness:.85}),_=new X({color:1908257,roughness:.55,metalness:.5}),v=new X({color:5990970,roughness:.6,metalness:.2}),y=new X({color:12854042,roughness:.45,metalness:.3}),b=new X({color:14262811,roughness:.4,metalness:.4}),x=e=>(t.add(e),e),S=fm.sill;x(new q(sm(pm(),1.94,.07),n));let C=sm(mm(),1.7,.05),w=C.getAttribute(`position`);for(let e=0;e<w.count;e++){let t=Math.min(1,Math.max(0,(w.getY(e)-fm.belt)/.74));w.setX(e,w.getX(e)*(1-.06*t))}C.computeVertexNormals(),x(new q(C,a)),x($(1.62,.07,2.84,.03,n,0,fm.roof,.74));for(let e of[-1,1]){let t=$(.06,.82,.07,.015,i,e*.83,1.53,-.8);t.rotation.x=.46,x(t),x($(.06,.76,.1,.015,i,e*.855,1.54,.55)),x($(.06,.78,.22,.02,n,e*.84,1.54,2.06));for(let t of[-.86,.38,1.38])x($(.012,.52,.008,.003,r,e*.975,.9,t));for(let t of[-.2,.95])x($(.03,.035,.16,.012,o,e*.985,1.05,t));x($(.05,.04,.16,.015,r,e*.99,1.19,-.9)),x($(.1,.17,.11,.035,n,e*1.12,1.3,-.9)),x($(.12,.03,.03,.01,r,e*1.04,1.2,-.9)),x(hm([e*1,.47,-.95],[e*1,.47,.95],.052,g));for(let t of[-.85,0,.85])x($(.05,.12,.06,.012,g,e*.97,.52,t));for(let t of[fm.axleF,fm.axleR]){let n=new q(new Vo(fm.arch+.02,.05,8,28,Math.PI),r);n.rotation.y=Math.PI/2,n.position.set(e*1,S,t),n.scale.set(1,1,1.9),x(n)}let a=new q(new Y(.085,.085,.06,28),s);a.rotation.x=Math.PI/2,a.position.set(e*.7,.9,-2.02),x(a);let d=new q(new Vo(.097,.01,8,28),c);d.position.set(e*.7,.9,-2.05),x(d),x($(.1,.05,.05,.02,l,e*.93,.84,-1.98)),x($(.13,.07,.05,.02,s,e*.62,.64,-2.2)),x($(.12,.36,.08,.035,u,e*.93,.98,2.3))}x($(.9,.3,.08,.04,i,0,.86,-2));for(let e of[.78,.86,.94])x($(.84,.018,.03,.008,r,0,e,-2.04));x($(2,.2,.2,.06,r,0,.64,-2.1)),x($(.62,.14,.16,.03,g,0,.64,-2.2)),x($(1.5,.05,.62,.02,g,0,.5,-1.75)),x($(2,.22,.2,.06,r,0,.64,2.4)),x($(1.3,.05,.5,.02,g,0,.5,2)),x($(.5,.11,.02,.008,d,.55,.7,2.51));for(let[e,t]of[[-2.22,-1],[2.52,1]])for(let n of[-1,1]){x($(.1,.16,.04,.01,g,n*.72,.62,e));let r=new q(new Vo(.055,.014,8,20),y);r.position.set(n*.72,.56,e+t*.035),x(r)}x($(1.2,.06,2.2,.02,r,0,.5,0));for(let e of[fm.axleF,fm.axleR]){x(hm([-fm.track/2,fm.wheelR,e],[fm.track/2,fm.wheelR,e],.05,r,12));let t=new q(new Bo(.15,16,12),m);t.position.set(.08,fm.wheelR,e+(e<0?.05:-.05)),t.scale.set(1,.9,.85),x(t);for(let t of[-1,1])x(hm([t*.58,fm.wheelR+.06,e+.14],[t*.62,1,e+.14],.03,b,8))}x(hm([0,.5,fm.axleF],[0,.48,fm.axleR],.035,r,8));for(let e of[-1,1])x($(.04,.04,2.4,.012,_,e*.72,2.07,1.6/2));for(let e of[-.4,2])x($(1.48,.04,.04,.012,_,0,2.07,e));for(let e=0;e<9;e++)x($(1.44,.024,.03,.008,_,0,2.065,-.25+e*.26));for(let e of[-1,1])for(let t of[-.30000000000000004,.75,1.9])x($(.05,.1,.05,.012,_,e*.72,1.99,t));x($(1,.07,.07,.02,i,0,2.14,-.36000000000000004)),x($(.96,.04,.02,.01,c,0,2.14,-.405)),x($(.9,.3,.55,.05,r,-.2,2.25,1.15)),x($(.36,.46,.18,.03,v,.45,2.32,1.72)),x(hm([.97,.98,-1.3],[.97,1.2,-.96],.045,r,10)),x(hm([.97,1.18,-.97],[.97,1.96,-.62],.045,r,10)),x(hm([.97,1.98,-.62],[.97,2,-.8],.062,r,12)),x($(.12,.2,.14,.03,r,.97,1.05,-1.33)),lm(t,0);let T={tyre:f,rim:p,disc:m,hub:o,bolt:h},E=gm(T);lm(E,1),E.rotation.y=-Math.PI/2,E.position.set(0,1.28,2.6),x(E),x($(.3,.1,.12,.02,g,0,1.28,2.42));let D=[],O=[];for(let e of[-1,1])for(let[n,r]of[[fm.axleF,!0],[fm.axleR,!1]]){let i=gm(T);lm(i,1),e<0&&(i.rotation.y=Math.PI);let a=new U;if(a.add(i),r){let r=new U;r.position.set(e*(fm.track/2),fm.wheelR,n),r.add(a),t.add(r),O.push(r)}else a.position.set(e*(fm.track/2),fm.wheelR,n),t.add(a);D.push(a)}for(let e of[n,r,i,a,o,f,p,m,d,g,_,v,y,b,h])um(e);return t.traverse(e=>{let t=e;t.isMesh&&(t.castShadow=!0,t.receiveShadow=!0)}),t.add(dm(fm.track,fm.axleF,fm.axleR)),{group:t,wheels:D,steered:O,lampMat:new X,brakeMats:[u],spinPerMetre:-1/fm.wheelR}}function vm(e,t=!1){if(t)return _m(e);let n=new U,r=new Qo({color:e,metalness:.55,roughness:.32,clearcoat:1,clearcoatRoughness:.06}),i=new X({color:1513498,roughness:.78,metalness:0}),a=new Qo({color:855568,roughness:.25,metalness:.2,clearcoat:.6}),o=new Qo({color:988184,roughness:.04,metalness:.1,clearcoat:1,clearcoatRoughness:.02,reflectivity:.6}),s=new X({color:14211806,roughness:.12,metalness:1}),c=new Qo({color:13226712,roughness:.05,metalness:.85,clearcoat:1}),l=new X({color:16777215,emissive:16054015,emissiveIntensity:1.4}),u=new X({color:13137944,roughness:.3,emissive:2757636}),d=new X({color:6949384,roughness:.18,metalness:.1,emissive:1705220,emissiveIntensity:.35}),f=new X({color:15263454,roughness:.5}),p=new X({color:1710619,roughness:.9,metalness:0}),m=new X({color:12172480,roughness:.28,metalness:.9}),h=new X({color:3816511,roughness:.55,metalness:.7}),g=e=>(n.add(e),e);g(new q(sm(am(),1.88,.07),r));let _=sm(om(),1.66,.05),v=_.getAttribute(`position`);for(let e=0;e<v.count;e++){let t=Math.min(1,Math.max(0,(v.getY(e)-1.02)/.68));v.setX(e,v.getX(e)*(1-.13*t))}_.computeVertexNormals(),g(new q(_,o)),g($(1.36,.05,1.72,.022,r,0,1.715,.83));for(let e of[-1,1]){let t=$(.03,.5,.34,.012,r,e*.735,1.39,1.83);t.rotation.z=e*.13,t.rotation.x=-.24,g(t);let n=$(.025,.6,.09,.01,a,e*.765,1.35,.42);n.rotation.z=e*.13,g(n);for(let t of[-.86,.38,1.38])g($(.012,.56,.008,.003,i,e*.945,.76,t));for(let t of[-.2,.95])g($(.03,.035,.16,.012,s,e*.955,.95,t));g($(.2,.15,.12,.04,r,e*1.02,1.12,-.82)),g($(.05,.04,.08,.015,i,e*.93,1.08,-.82)),g($(.06,.13,1.7,.04,i,e*.93,.43,0)),g($(.05,.035,1.55,.015,i,e*.6,1.765,.85));for(let t of[.15,1.55])g($(.05,.05,.08,.015,i,e*.6,1.74,t));for(let t of[im.axleF,im.axleR]){let n=new q(new Vo(im.arch+.02,.045,8,24,Math.PI),i);n.rotation.y=Math.PI/2,n.position.set(e*.925,.36,t),n.scale.set(1,1,1),g(n)}g($(.42,.13,.08,.035,c,e*.62,.84,-2.3)),g($(.34,.025,.03,.01,l,e*.62,.895,-2.34)),g($(.1,.05,.05,.02,u,e*.86,.8,-2.28)),g($(.12,.06,.04,.018,c,e*.66,.47,-2.355)),g($(.36,.15,.08,.035,d,e*.66,.95,2.29)),g($(.04,.14,.2,.015,d,e*.925,.95,2.17))}g($(1,.26,.08,.04,a,0,.7,-2.3));for(let e of[.63,.7,.77])g($(.94,.018,.03,.008,s,0,e,-2.34));g($(1.84,.18,.16,.07,i,0,.42,-2.27)),g($(.9,.05,.3,.02,s,0,.36,-2.18)),g($(.5,.11,.02,.008,f,0,.535,-2.36)),g($(1.84,.22,.16,.07,i,0,.45,2.27)),g($(.5,.11,.02,.008,f,0,.74,2.33)),g($(1.3,.04,.22,.02,r,0,1.72,2.02)),g($(1.5,.2,3.3,.05,i,0,.3,0)),t&&lm(n,0);let y=[],b=[],x={tyre:p,rim:m,disc:h,hub:s};for(let e of[-1,1])for(let[r,i]of[[im.axleF,!0],[im.axleR,!1]]){let a=cm(x);t&&lm(a,1),e<0&&(a.rotation.y=Math.PI);let o=new U;if(o.add(a),i){let t=new U;t.position.set(e*(im.track/2),im.wheelR,r),t.add(o),n.add(t),b.push(t)}else o.position.set(e*(im.track/2),im.wheelR,r),n.add(o);y.push(o)}if(t)for(let e of[r,i,a,o,s,p,m,h,f])um(e);return n.traverse(e=>{let t=e;t.isMesh&&(t.castShadow=!0,t.receiveShadow=!0)}),t&&n.add(dm()),{group:n,wheels:y,steered:b,lampMat:new X,brakeMats:[d],spinPerMetre:-1/im.wheelR}}var ym=`/assets/cars/gaz67_v4.glb`,bm={wheelR:.4167,track:1.67,axleF:-1.4,axleR:1.4};function xm(){let e=new Rs,n=async(n,r,i=1)=>{let a=await e.loadAsync(`/assets/cars/gaz/${n}`);return a.wrapS=a.wrapT=t,a.colorSpace=r?He:``,a.repeat.set(i,i),a.anisotropy=4,a};return Promise.all([n(`paint_wear.jpg`,!1),n(`paint_nor.jpg`,!1),n(`leather_diff.jpg`,!0,3),n(`leather_nor.jpg`,!1,3),n(`tread_nor.jpg`,!1)]).then(([e,t,n,r,i])=>({wear:e,paintNor:t,leather:n,leatherNor:r,tread:i}))}function Sm(e,t,n){e.customProgramCacheKey=()=>`gaz-${n}`,e.onBeforeCompile=e=>{e.uniforms.tWear={value:t.wear},e.uniforms.uBody={value:+!!t.body},e.uniforms.uDirt={value:t.dirt},e.uniforms.uScratch={value:t.scratch},e.uniforms.uChip={value:t.chip},e.uniforms.uRing={value:+!!t.rings},e.uniforms.uDirtCol={value:new W(t.dirtCol)},e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
varying vec2 vGuv;
varying vec3 vGp;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vGuv = uv;
vGp = position;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
varying vec2 vGuv;
varying vec3 vGp;
uniform sampler2D tWear;
uniform float uBody, uDirt, uScratch, uChip, uRing;
uniform vec3 uDirtCol;`).replace(`#include <color_fragment>`,`#include <color_fragment>
        vec3 gw = texture2D(tWear, vGuv).rgb;
        vec3 gw2 = texture2D(tWear, vGuv * 0.37 + vec2(0.31, 0.57)).rgb;
        float gDirt;
        if (uBody > 0.5) {
          float gh = vGp.y + (gw2.b - 0.5) * 0.55 + (gw.b - 0.5) * 0.2;
          float gArch = 1.0 - smoothstep(0.45, 0.95, length(vec2(abs(vGp.z) - 1.4, vGp.y - 0.417)));
          gDirt = max(1.0 - smoothstep(0.12, 0.62, gh), gArch * 0.85);
        } else {
          gDirt = smoothstep(0.25, 0.8, gw2.b + 0.25 * gw.b);
        }
        gDirt = clamp(gDirt * uDirt, 0.0, 1.0);
        float gScr = gw.r * uScratch * (1.0 - gDirt);
        float gChip = smoothstep(0.35, 0.75, gw.g * (0.5 + gw2.g)) * uChip * (1.0 - gDirt);
        diffuseColor.rgb *= 0.88 + 0.24 * gw.b;
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.30, 0.31, 0.31), gScr * 0.9);
        diffuseColor.rgb = mix(diffuseColor.rgb, vec3(0.17, 0.075, 0.04), gChip * 0.8);
        diffuseColor.rgb = mix(diffuseColor.rgb, uDirtCol * (0.7 + 0.6 * gw.b), gDirt * 0.8);
        float gR = length(vGp.yz);
        diffuseColor.rgb *= 1.0 - uRing * step(gR, 0.39) * (0.3 * smoothstep(0.55, 0.9, sin(gR * 150.0)) * step(0.2, gR) + 0.35 * (1.0 - smoothstep(0.0, 0.03, abs(gR - 0.33))));`).replace(`#include <roughnessmap_fragment>`,`#include <roughnessmap_fragment>
        roughnessFactor = clamp(roughnessFactor * (0.75 + 0.55 * gw.b), 0.05, 1.0);
        roughnessFactor = mix(roughnessFactor, 0.34, gScr * 0.6);
        roughnessFactor = mix(roughnessFactor, 0.97, gDirt * 0.85);`).replace(`#include <metalnessmap_fragment>`,`#include <metalnessmap_fragment>
        metalnessFactor = mix(metalnessFactor, 0.8, gScr * 0.6);
        metalnessFactor = mix(metalnessFactor, 0.0, gDirt * 0.85);`)}}function Cm(e,t,n=!1,r=null){let i=new U,a=e.clone(!0);i.add(a),i.updateMatrixWorld(!0);let o=e=>new X(e),s=o({color:t,metalness:.12,roughness:.58}),c=o({color:t,metalness:.12,roughness:.58}),l=o({color:1712678,roughness:.12,metalness:.2,transparent:!0,opacity:.35,depthWrite:!1}),u=o({color:10132896,roughness:.42,metalness:.85}),d=o({color:1710619,roughness:.92,metalness:0}),f=o({color:1710619,roughness:.92,metalness:0}),p=o({color:1513498,roughness:.72,metalness:.15}),m=o({color:2303014,roughness:.55,metalness:.6}),h=o({color:3877920,roughness:.82,metalness:0}),g=o({color:15131604,roughness:.2,metalness:.1,emissive:2828834,emissiveIntensity:.4}),_=o({color:9047304,roughness:.25,metalness:.1,emissive:1705220,emissiveIntensity:.35});if(r){s.normalMap=r.paintNor,s.normalScale.set(1.1,1.1),c.normalMap=r.paintNor,c.normalScale.set(1.1,1.1),u.normalMap=r.paintNor,u.normalScale.set(.4,.4),m.normalMap=r.paintNor,m.normalScale.set(.4,.4),f.normalMap=r.tread,f.normalScale.set(2,2),h.color.set(8022620),h.map=r.leather,h.normalMap=r.leatherNor,h.normalScale.set(.8,.8),h.roughness=.7;let e=(e,t,n)=>({wear:r.wear,body:!0,dirt:e,scratch:t,chip:n,dirtCol:8088146});Sm(s,e(1,.9,.55),`paint`),Sm(c,{wear:r.wear,body:!1,dirt:.8,scratch:.7,chip:.4,dirtCol:8088146},`rim`),Sm(u,e(.55,.5,0),`chrome`),Sm(m,e(1,.6,0),`metal`),Sm(f,{wear:r.wear,body:!1,dirt:.4,scratch:0,chip:0,dirtCol:6115395,rings:!0},`tyre`),Sm(d,e(.6,0,0),`rubber`),Sm(p,e(.7,0,0),`black`)}let v=(e,t)=>{let n=e.name;return/khaki/.test(n)?t?c:s:/glass/.test(n)?l:/clear metal/.test(n)?u:/rubber/.test(n)?t?f:d:/black plastic/.test(n)?p:/black metal/.test(n)?m:/leather/.test(n)?h:/white light/.test(n)?g:/red light/.test(n)?_:e.clone()},y=[];a.traverse(e=>{let t=e;if(!t.isMesh)return;t.castShadow=!0,t.receiveShadow=!0;let n=/wheel_/i.test(t.name);t.material=Array.isArray(t.material)?t.material.map(e=>v(e,n)):v(t.material,n),n&&y.push(t)});let b=[],x=[],S=new tr,C=new V;for(let e of y){S.setFromObject(e).getCenter(C);let t=C.z<0,n=new U;if(n.position.copy(C),t){let e=new U;e.position.copy(C),n.position.set(0,0,0),e.add(n),i.add(e),x.push(e)}else i.add(n);i.updateMatrixWorld(!0),n.attach(e),b.push(n)}return n&&i.add(dm(bm.track,bm.axleF,bm.axleR)),{group:i,wheels:b,steered:x,lampMat:new X,brakeMats:[_],spinPerMetre:-1/bm.wheelR}}var wm=`f1_v1`;function Tm(){try{let e=new URLSearchParams(window.location.search).get(`racelook`);if(e==="default"||e===`f1_v1`)return e}catch{}return wm}var Em=-1.4,Dm=1.4,Om=.8,km=.36;function Am(e){let t=[],n=e=>{let[t,n,r,i,a=n]=e;return[[-n,r,t],[n,r,t],[a,i,t],[-a,i,t]]},r=(e,n,r,i)=>t.push(...e,...n,...r,...e,...r,...i);for(let t=0;t+1<e.length;t++){let i=n(e[t]),a=n(e[t+1]);r(i[0],a[0],a[1],i[1]),r(i[1],a[1],a[2],i[2]),r(i[2],a[2],a[3],i[3]),r(i[3],a[3],a[0],i[0])}let i=n(e[0]),a=n(e[e.length-1]);r(i[0],i[1],i[2],i[3]),r(a[1],a[0],a[3],a[2]);let o=new Lr;o.setAttribute(`position`,new K(t,3));let s=o.toNonIndexed();return s.computeVertexNormals(),s}function jm(e,t=20,n=4){let r=e.map(e=>{let[t,n,r,i,a=n]=e;return[t,n,r,i,a]}),i=(e,t,n,r,i)=>.5*(2*t+(-e+n)*i+(2*e-5*t+4*n-r)*i*i+(-e+3*t-3*n+r)*i*i*i),a=[];for(let e=0;e+1<r.length;e++){let t=r[Math.max(0,e-1)],o=r[e],s=r[e+1],c=r[Math.min(r.length-1,e+2)];for(let e=0;e<n;e++){let r=e/n;a.push([0,1,2,3,4].map(e=>i(t[e],o[e],s[e],c[e],r)))}}a.push(r[r.length-1]);let o=[],s=a.map(e=>{let[n,r,i,a,o]=e,s=[],c=(i+a)/2,l=Math.max(1e-4,(a-i)/2);for(let e=0;e<t;e++){let i=e/t*Math.PI*2,a=Math.cos(i),u=Math.sin(i),d=.55,f=Math.sign(a)*Math.abs(a)**d,p=Math.sign(u)*Math.abs(u)**d,m=p>0?r+(o-r)*p:r;s.push([f*m,c+p*l,n])}return s});for(let e=0;e+1<s.length;e++)for(let n=0;n<t;n++){let r=(n+1)%t,i=s[e][n],a=s[e][r],c=s[e+1][n],l=s[e+1][r];o.push(...i,...c,...a,...a,...c,...l)}for(let[e,n]of[[0,!1],[s.length-1,!0]]){let r=a[e],i=[0,(r[2]+r[3])/2,r[0]];for(let r=0;r<t;r++){let a=s[e][r],c=s[e][(r+1)%t];n?o.push(...i,...a,...c):o.push(...i,...c,...a)}}let c=Vd(new Lr().setAttribute(`position`,new K(o,3)),1e-4);return c.computeVertexNormals(),c}function Mm(e,t,n,r){let i=[];for(let e=0;e<=14;e++){let a=e/14,o=(a-.5)*t,s=n*Math.sqrt(Math.max(0,1-(2*a-1)**2))*(1-.3*a)+r*Math.sin(Math.PI*a);i.push([o,s])}for(let e=14;e>=0;e--){let a=e/14,o=(a-.5)*t,s=-n*.45*Math.sqrt(Math.max(0,1-(2*a-1)**2))+r*Math.sin(Math.PI*a)*.8;i.push([o,s])}let a=new Ja;i.forEach(([e,t],n)=>n?a.lineTo(e,t):a.moveTo(e,t)),a.closePath();let o=new No(a,{depth:e,bevelEnabled:!1,curveSegments:4});return o.rotateY(-Math.PI/2),o.translate(e/2,0,0),o.computeVertexNormals(),o}function Nm(e){let t=km,n=e/2,r=t*.6,i=[];i.push(new B(r,-n+.01)),i.push(new B(t*.8,-n)),i.push(new B(t*.93,-n+.004)),i.push(new B(t*.985,-n+.03)),i.push(new B(t,-n+.07)),i.push(new B(t,n-.07)),i.push(new B(t*.985,n-.03)),i.push(new B(t*.93,n-.004)),i.push(new B(t*.8,n)),i.push(new B(r,n-.01));let a=new Lo(i,48);return a.rotateZ(-Math.PI/2),a}function Pm(e,t=!1){let n=new U,r=new Qo({color:e,metalness:.35,roughness:.3,clearcoat:1,clearcoatRoughness:.08,side:2}),i=new X({color:1316119,roughness:.45,metalness:.25,side:2}),a=new Qo({color:1776671,roughness:.3,metalness:.3,clearcoat:.8,side:2}),o=new X({color:657931,roughness:.75,metalness:.1,side:2}),s=new X({color:1447446,roughness:.95,metalness:0}),c=new X({color:2500394,roughness:.35,metalness:.8}),l=new X({color:10133156,roughness:.3,metalness:.9}),u=new Qo({color:15921902,roughness:.2,metalness:.1,clearcoat:1}),d=new Qo({color:1711396,roughness:.05,metalness:.6,clearcoat:1}),f=new X({color:6949384,roughness:.2,metalness:.1,emissive:1705220,emissiveIntensity:.35});t&&(r.metalness=.08,r.roughness=.22,r.clearcoat=1,r.clearcoatRoughness=.03,r.envMapIntensity=1.6,i.roughness=.38,i.metalness=.15,a.roughness=.22,a.envMapIntensity=1.4,c.color.set(11843774),c.roughness=.28,c.metalness=.95,c.side=2,l.color.set(12896462));let p=(e,t=n)=>(e.castShadow=!0,e.receiveShadow=!0,t.add(e),e),m=(e,t,n,r,i,a,o,s)=>{let c=new q(new J(e,t,n),r);return c.position.set(i,a,o),p(c,s)},h=(e,n,r=0)=>{let i=new q(t?jm(e):Am(e),n);return i.position.x=r,p(i)},g=(e,t,n,r)=>{let i=new V(...e),a=new V(...t),o=new q(new Y(n,n,i.distanceTo(a),8),r);return o.position.copy(i).add(a).multiplyScalar(.5),o.quaternion.setFromUnitVectors(new V(0,1,0),a.clone().sub(i).normalize()),p(o)};h([[-1.45,.62,.03,.06],[1.55,.72,.03,.06],[1.95,.62,.03,.06]],i),m(.3,.01,2.4,new X({color:5916210,roughness:.8}),0,.026,0),h([[-2.42,.07,.2,.27,.05],[-2.1,.1,.19,.31,.08],[-1.6,.15,.2,.4,.12],[-1.1,.22,.18,.5,.18],[-.6,.3,.14,.58,.26]],r);for(let e of[-1,1])g([e*.05,.2,-2.3],[e*.05,.1,-2.36],.016,i);if(t){let e=(e,t,n,r,i,a,o,s)=>{let c=new q(Mm(e,t,n,r),i);return c.position.set(0,a,o),c.rotation.x=s,p(c)};e(1.8,.42,.03,.012,a,.065,-2.5,.06),e(1.7,.2,.022,.02,r,.12,-2.38,.28),e(1.6,.14,.018,.018,r,.175,-2.29,.45);for(let e of[-1,1]){let t=new Ja;t.moveTo(-2.72,.03),t.lineTo(-2.16,.03),t.quadraticCurveTo(-2.14,.2,-2.22,.27),t.lineTo(-2.6,.29),t.quadraticCurveTo(-2.73,.27,-2.72,.03);let n=new No(t,{depth:.018,bevelEnabled:!0,bevelSize:.004,bevelThickness:.004,bevelSegments:2});n.rotateY(-Math.PI/2);let a=new q(n,r);a.position.x=e*.9-.009,p(a),m(.02,.03,.26,i,e*.9,.285,-2.36)}}else{m(1.8,.022,.4,a,0,.07,-2.5);let e=m(1.66,.016,.18,r,0,.125,-2.37);e.rotation.x=.25;let t=m(1.56,.014,.12,r,0,.18,-2.28);t.rotation.x=.42;for(let e of[-1,1])m(.018,.22,.52,r,e*.9,.16,-2.44),m(.02,.035,.3,i,e*.9,.28,-2.36)}h([[-.6,.3,.12,.58,.26],[-.2,.34,.1,.62,.3],[.45,.34,.1,.6,.3],[.8,.3,.1,.66,.24]],r),m(.42,.02,.72,o,0,.6,-.02);for(let e of[-1,1])m(.04,.06,.78,i,e*.24,.63,-.02);h([[.36,.2,.6,.7,.18],[.62,.18,.62,.7,.16]],r);let _=new q(new Bo(.13,20,14),u);_.position.set(0,.7,.04),_.scale.set(1,1.02,1.12),p(_);let v=new q(new Bo(.132,18,10,Math.PI/2-.85,1.7,1,.62),d);v.position.copy(_.position),v.scale.copy(_.scale),p(v);let y=new q(new Vo(.31,.024,10,40,Math.PI*1.2),a);y.rotation.x=Math.PI/2,y.rotation.z=-Math.PI*.1,y.scale.set(1,1.45,1),y.position.set(0,.84,-.02),p(y),g([0,.6,-.46],[0,.85,-.45],.022,a);for(let e of[-1,1])g([e*.28,.62,.32],[e*.29,.84,.26],.02,a);for(let e of[-1,1])g([e*.28,.6,-.4],[e*.44,.66,-.38],.011,i),m(.12,.05,.035,r,e*.48,.67,-.38);for(let e of[-1,1])h([[-.62,.17,.1,.44,.15],[-.3,.21,.08,.46,.19],[.4,.2,.08,.42,.17],[1.1,.13,.1,.34,.1],[1.45,.06,.14,.28,.04]],r,e*.5),m(.25,.2,.02,o,e*.5,.28,-.625),m(.012,.22,.42,i,e*.66,.2,-.95);if(h([[.45,.24,.3,.66,.12],[.9,.22,.3,.64,.1],[1.5,.16,.32,.56,.07],[2,.09,.34,.46,.04]],r),h([[.36,.1,.66,.86,.08],[.62,.11,.66,.84,.09]],r),m(.13,.11,.01,o,0,.755,.355),m(.016,.22,1.05,r,0,.66,1.3),h([[1.8,.08,.28,.44,.06],[2.2,.07,.3,.42,.05]],i),t){let e=(e,t,n,r,i,a)=>{let o=new q(Mm(.92,e,t,.02),n);o.position.set(0,r,i),o.rotation.x=a,p(o)};e(.24,.025,a,.62,2.08,-.1),e(.3,.026,r,.88,2.08,-.2),e(.16,.02,r,.96,2.19,-.45)}else{m(.92,.025,.22,a,0,.62,2.08);let e=m(.92,.022,.28,r,0,.88,2.08);e.rotation.x=-.18;let t=m(.92,.018,.14,r,0,.96,2.19);t.rotation.x=-.42}for(let e of[-1,1]){if(t){let t=new Ja;t.moveTo(1.84,.6),t.lineTo(2.2,.58),t.quadraticCurveTo(2.33,.6,2.3,.74),t.lineTo(2.24,.97),t.quadraticCurveTo(2.22,1.02,2.14,1.02),t.lineTo(1.9,.99),t.quadraticCurveTo(1.83,.97,1.84,.88),t.closePath();let n=new No(t,{depth:.016,bevelEnabled:!0,bevelSize:.004,bevelThickness:.003,bevelSegments:2,curveSegments:8});n.rotateY(-Math.PI/2);let i=new q(n,r);i.position.x=e*.47+.008,p(i)}else h([[1.86,.01,.56,1.02],[2.3,.01,.6,1,.01]],r,e*.47);g([e*.07,.46,1.92],[e*.07,.64,2.06],.014,i)}h([[1.7,.46,.04,.08],[2.08,.5,.04,.2]],i);for(let e of[-.32,-.11,.11,.32])m(.012,.12,.36,a,e,.11,1.9);m(.07,.09,.025,f,0,.36,2.21);for(let e of[-1,1]){let t=e*.66;g([e*.22,.18,-1.5999999999999999],[t,.2,Em],.015,i),g([e*.22,.18,-1.2],[t,.2,Em],.015,i),g([e*.24,.42,-1.5799999999999998],[t,.44,Em],.015,i),g([e*.24,.42,-1.22],[t,.44,Em],.015,i),g([e*.14,.2,1.15],[t,.2,Dm],.015,i),g([e*.14,.2,1.6199999999999999],[t,.2,Dm],.015,i),g([e*.1,.46,1.18],[t,.44,Dm],.015,i),g([e*.1,.46,1.5999999999999999],[t,.44,Dm],.015,i),g([t,.44,Em],[e*.2,.2,-1.1199999999999999],.011,l),g([t,.2,Dm],[e*.1,.5,1.0799999999999998],.011,l)}let b=[],x=[],S=e=>{let n=new U;if(t){let t=new q(Nm(e),s);p(t,n);for(let t of[-1,1]){let r=km*.6,i=new Lo([new B(0,0),new B(r*.35,-.012),new B(r*.8,-.006),new B(r*.97,.006),new B(r,.02)],40);i.rotateZ(t>0?-Math.PI/2:Math.PI/2);let a=new q(i,c);a.position.x=t*(e/2-.012),p(a,n);let s=new q(new Y(.034,.04,.03,6),l);s.rotation.z=Math.PI/2,s.position.x=t*(e/2+.004),p(s,n);for(let i=0;i<8;i++){let a=i/8*Math.PI*2+.2,s=new q(new Y(.014,.014,.006,10),o);s.rotation.z=Math.PI/2,s.position.set(t*(e/2-.016),Math.cos(a)*r*.62,Math.sin(a)*r*.62),p(s,n)}}return n}let r=new q(new Y(km,km,e,40),s);r.rotation.z=Math.PI/2,p(r,n);for(let t of[-1,1]){let r=new q(new Vo(.32999999999999996,.03,8,40),s);r.rotation.y=Math.PI/2,r.position.x=t*(e/2-.004),p(r,n);let i=new q(new Y(km*.58,km*.58,.012,28),c);i.rotation.z=Math.PI/2,i.position.x=t*(e/2+.002),p(i,n);let a=new q(new Y(.032,.032,.03,12),l);a.rotation.z=Math.PI/2,a.position.x=t*(e/2+.012),p(a,n);for(let r=0;r<6;r++){let i=r/6*Math.PI*2,a=m(.012,km*.46,.028,l,t*(e/2+.01),Math.cos(i)*km*.28,Math.sin(i)*km*.28,n);a.rotation.x=-i}}return n};for(let e of[-1,1]){let t=new U;t.position.set(e*Om,km,Em);let r=S(.305);t.add(r),n.add(t),x.push(t),b.push(r);let i=S(.405);i.position.set(e*Om,km,Dm),n.add(i),b.push(i)}return{group:n,wheels:b,steered:x,lampMat:f,brakeMats:[f],spinPerMetre:1/km}}var Fm=`circuit_v2`;function Im(){try{let e=new URLSearchParams(window.location.search).get(`circuitlook`);if(e==="default"||e===`circuit_v2`)return e}catch{}return Fm}function Lm(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}var Rm=`
vec3 c2grass(vec2 xz, sampler2D gm) {
  vec2 uvA = xz / 7.0;
  vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * xz / 5.1 + vec2(0.37, 0.11);
  float bn = smoothstep(0.35, 0.65, c2fbm(xz * 0.03));
  vec3 g = mix(texture2D(gm, uvA), texture2D(gm, uvB), bn).rgb;
  g *= vec3(0.46, 1.12, 0.36) * (0.80 + 0.34 * c2fbm(xz * 0.015));
  // mowing bands running across the world, soft
  float mow = sin(xz.x * 0.11 + 0.6 * c2n(xz * 0.01)) * 0.5 + 0.5;
  g *= 0.94 + 0.10 * mow;
  return g;
}
`,zm=`
float c2h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float c2n(vec2 p) {
  vec2 i = floor(p); vec2 f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(c2h(i), c2h(i + vec2(1, 0)), f.x), mix(c2h(i + vec2(0, 1)), c2h(i + vec2(1, 1)), f.x), f.y);
}
float c2fbm(vec2 p) { return 0.55 * c2n(p) + 0.3 * c2n(p * 2.3 + 7.1) + 0.15 * c2n(p * 5.1 + 3.7); }
`,Bm=class{v;world;ready_=!1;env=null;contactTex=null;constructor(e,t){this.v=e,this.world=t}ready(){return this.ready_}build(){let e=this.v,t=this.world;this.fixTerrain(),this.hideOldBarriers(),this.addGuardrail(),this.addKerbs(),this.addScenery(),this.addHills(),this.addGroundFill(),this.sky(),this.lighting(),Promise.all([e.tex(`/assets/ground/asphalt_diff.jpg`,!0),e.tex(`/assets/ground/asphalt_nor.jpg`,!1),e.tex(`/assets/ground/grass_diff.jpg`,!0),e.tex(`/assets/ground/grass_nor.jpg`,!1),new Ep().loadAsync(`/assets/woods/sky/woods_env_1k.hdr`)]).then(([n,r,i,a,o])=>{if(this.disposed||e.world!==t){o.dispose();return}if(this.roadMaterial(n,r,i,a),this.grassMaterial(i,a),this.groundFill){let e=this.groundFill.material;e.map=i,e.normalMap=a,e.color.setRGB(1,1,1),e.onBeforeCompile=e=>{e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
varying vec2 vWXZ;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vWXZ = (modelMatrix * vec4(position, 1.0)).xz;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
varying vec2 vWXZ;
`+zm+Rm).replace(`#include <map_fragment>`,`{ diffuseColor *= vec4(c2grass(vWXZ, map), 1.0); }`)},e.customProgramCacheKey=()=>`circuit-v2-fill`,e.needsUpdate=!0}o.mapping=303;let s=new Yc(e.renderer);this.env=s.fromEquirectangular(o).texture,s.dispose(),o.dispose(),e.scene.environment=this.env,e.scene.environmentIntensity=1.15,this.ready_=!0}).catch(e=>{console.warn(`circuit_v2 assets`,e),this.ready_=!0})}disposed=!1;dispose(){this.disposed=!0,this.env?.dispose(),this.contactTex?.dispose(),this.distTex?.dispose()}distTex=null;distInfo={minX:0,minZ:0,sx:1,sz:1};buildDistField(){let e=this.world,t=this.v.terrainMesh.geometry.getAttribute(`position`),n=1/0,r=-1/0,i=1/0,a=-1/0;for(let e=0;e<t.count;e++)n=Math.min(n,t.getX(e)),r=Math.max(r,t.getX(e)),i=Math.min(i,t.getZ(e)),a=Math.max(a,t.getZ(e));let o=1024,c=new Uint8Array(o*o);for(let t=0;t<o;t++)for(let s=0;s<o;s++){let l=n+(s+.5)/o*(r-n),u=i+(t+.5)/o*(a-i);c[t*o+s]=Math.min(255,Math.round(mp(e,l,u).dist*4))}let l=new wi(c,o,o,O,u);l.minFilter=s,l.magFilter=s,l.needsUpdate=!0,this.distTex=l,this.distInfo={minX:n,minZ:i,sx:1/(r-n),sz:1/(a-i)}}fixTerrain(){this.world,this.v.terrainMesh&&this.buildDistField()}hideOldBarriers(){for(let e of this.v.stage.children){let t=e;if(!t.isInstancedMesh)continue;let n=t.geometry.parameters;n&&Math.abs(n.width-.26)<1e-6&&Math.abs(n.height-.7)<1e-6&&Math.abs(n.depth-3.5)<1e-6&&(t.visible=!1)}}stations(e){let t=this.world.samples,n=[],r=t.length;for(let i=0;i<r;i++){let a=t[i],o=t[(i+1)%r],s=Math.hypot(o.x-a.x,o.z-a.z)||e,c=Math.max(1,Math.round(s/e));for(let e=0;e<c;e++){let t=e/c,r=a.lx+(o.lx-a.lx)*t,i=a.lz+(o.lz-a.lz)*t,s=Math.hypot(r,i)||1;n.push({x:a.x+(o.x-a.x)*t,z:a.z+(o.z-a.z)*t,lx:r/s,lz:i/s,tx:a.tx,tz:a.tz})}}return n}addGuardrail(){let e=this.world,t=this.stations(2),n=t.length,r=e.halfWidth+.15,i=[],a=[];for(let o of[-1,1])for(let s=0;s<n;s++){let c=t[s],l=t[(s+1)%n],u=c.x+c.lx*o*r,d=c.z+c.lz*o*r,f=l.x+l.lx*o*r,p=l.z+l.lz*o*r,m=Q(e,u,d),h=Q(e,f,p),g=[[.4,0],[.5,.08],[.61,0],[.72,.08],[.82,0]],_=-c.lx*o,v=-c.lz*o;for(let e=0;e+1<g.length;e++){let[t,n]=g[e],[r,o]=g[e+1],s=i.length/3;i.push(u+_*n,m+t,d+v*n,f+_*n,h+t,p+v*n),i.push(u+_*o,m+r,d+v*o,f+_*o,h+r,p+v*o),a.push(s,s+1,s+2,s+1,s+3,s+2)}}let o=new Lr;o.setAttribute(`position`,new K(i,3)),o.setIndex(a),o.computeVertexNormals();let s=new q(o,new X({color:11844029,roughness:.4,metalness:.8,side:2}));s.castShadow=!0,s.receiveShadow=!0,s.name=`circuit-guardrail`,this.v.stage.add(s);let c=new J(.1,.78,.14),l=[],u=new H,d=new Pt,f=new V(1,1,1),p=new V;for(let i=0;i<n;i+=2){let n=t[i];for(let t of[-1,1]){let i=n.x+n.lx*t*(r+.07),a=n.z+n.lz*t*(r+.07);p.set(i,Q(e,i,a)+.37,a),d.setFromAxisAngle(new V(0,1,0),Math.atan2(-n.tx,-n.tz)),l.push(u.compose(p,d,f).clone())}}let m=new Ii(c,new X({color:9278102,roughness:.55,metalness:.7}),l.length);l.forEach((e,t)=>m.setMatrixAt(t,e)),m.castShadow=!0,m.name=`circuit-posts`,this.v.stage.add(m)}addKerbs(){let e=this.world,t=e.samples,n=t.length,r=new Float32Array(n);for(let e=0;e<n;e++)if(Math.abs(t[e].curvature)>1/90)for(let i=-8;i<=13;i++){let a=(e+i+n)%n;r[a]===0&&(r[a]=Math.sign(t[e].curvature))}let i=[],a=[],o=[],s=new W(11740189),c=new W(15131354),l=[];for(let e=0;e<n;e++){let i=t[e],a=t[(e+1)%n],o=Math.hypot(a.x-i.x,a.z-i.z),s=Math.max(1,Math.round(o/.75));for(let t=0;t<s;t++){let n=t/s,c=i.lx+(a.lx-i.lx)*n,u=i.lz+(a.lz-i.lz)*n,d=Math.hypot(c,u)||1;l.push({x:i.x+(a.x-i.x)*n,z:i.z+(a.z-i.z)*n,lx:c/d,lz:u/d,s:i.s+o*n,k:i.curvature,zone:r[e]})}}let u=l.length;for(let t of[`in`,`out`])for(let n=0;n<u;n++){let r=l[n],d=l[(n+1)%u];if(r.zone===0||d.zone===0)continue;let f=r.zone,p=t===`in`?f:-f;if(t===`out`&&Math.abs(r.k)<1/60)continue;let m=t===`in`?1:.7,h=p*(e.halfWidth-m),g=p*(e.halfWidth+.05),_=Math.floor(r.s/1.5)%2==0?s:c,v=i.length/3;for(let t of[r,d])for(let[n,r]of[[h,.018],[g,.075]]){let o=t.x+t.lx*n,s=t.z+t.lz*n;i.push(o,Q(e,o,s)+r,s),a.push(_.r,_.g,_.b)}o.push(v,v+2,v+1,v+1,v+2,v+3);let y=i.length/3,b=_.clone().multiplyScalar(.72);for(let t of[r,d])for(let n of[.004,.02]){let r=t.x+t.lx*h,o=t.z+t.lz*h;i.push(r,Q(e,r,o)+n,o),a.push(b.r,b.g,b.b)}o.push(y,y+2,y+1,y+1,y+2,y+3)}let d=new Lr;d.setAttribute(`position`,new K(i,3)),d.setAttribute(`color`,new K(a,3)),d.setIndex(o),d.computeVertexNormals();let f=new q(d,new X({vertexColors:!0,roughness:.65,side:2,polygonOffset:!0,polygonOffsetFactor:-2,polygonOffsetUnits:-2}));f.receiveShadow=!0,f.name=`circuit-kerbs`,this.v.stage.add(f)}clearOfTrack(e,t,n){return mp(this.world,e,t).dist>this.world.halfWidth+n}centre(){let e=this.world.samples,t=0,n=0,r=0;for(let r of e)t+=r.x,n+=r.z;t/=e.length,n/=e.length;for(let i of e)r=Math.max(r,Math.hypot(i.x-t,i.z-n));return{cx:t,cz:n,far:r}}addScenery(){let e=this.v,t=this.world,r=Lm(91),i=Vp(!0),a=new X({color:5917242,roughness:.95});Promise.all([e.tex(`/assets/woods/trees/fir_branch_diff.jpg`,!0),e.tex(`/assets/woods/trees/fir_branch_alpha.jpg`,!1)]).then(([e,t])=>{for(let r of[e,t])r.wrapS=n,r.wrapT=n;i.map=e,i.alphaMap=t,i.needsUpdate=!0});let o=[this.pad(75,1,t.halfWidth+13,40,12),this.pad(45,-1,t.halfWidth+15,34,12)],s=(e,t)=>o.some(n=>Math.abs((e-n.x)*n.ax+(t-n.z)*n.az)<n.hl&&Math.abs((e-n.x)*n.bx+(t-n.z)*n.bz)<n.hw),c=zp.map((e,t)=>Bp(t)),l=zp.map(()=>[]),u=t.samples,d=0;for(let e=0;e<8e3&&d<420;e++){let e=u[Math.floor(r()*u.length)],n=(r()<.5?-1:1)*(t.halfWidth+10+r()**1.3*90),i=e.x+e.lx*n+(r()-.5)*8,a=e.z+e.lz*n+(r()-.5)*8;if(!this.clearOfTrack(i,a,9)||s(i,a))continue;let o=8+r()*9,c=new W().setRGB(.75+r()*.3,.85+r()*.2,.7+r()*.25).getHex();l[d%2].push({x:i,y:Q(t,i,a)-.1,z:a,s:o,ry:r()*6.28,tint:c}),d++}let{cx:f,cz:p,far:m}=this.centre();for(let e=0;e<700;e++){let n=r()*Math.PI*2,i=m+50+r()*140,a=f+Math.cos(n)*i,o=p+Math.sin(n)*i;this.clearOfTrack(a,o,12)&&!s(a,o)&&l[e%2].push({x:a,y:Q(t,a,o)-.2,z:o,s:10+r()*8,ry:r()*6.28,tint:13688008})}let h=new jn;l.forEach((t,n)=>{if(!t.length)return;let r=new Ii(c[n],[i,a],t.length);t.forEach((e,t)=>{h.position.set(e.x,e.y,e.z),h.rotation.set(0,e.ry,0),h.scale.set(e.s,e.s,e.s),h.updateMatrix(),r.setMatrixAt(t,h.matrix),r.setColorAt(t,new W(e.tint))}),r.name=`circuit-trees`,e.stage.add(r)}),this.addBuildings()}pad(e,t,n,r,i){let a=this.frame(e);return{x:a.x+a.lx*t*n,z:a.z+a.lz*t*n,ax:a.tx,az:a.tz,bx:a.lx,bz:a.lz,hl:r,hw:i}}frame(e){let t=this.world.samples,n=t[0];for(let r of t)Math.abs(r.s-e)<Math.abs(n.s-e)&&(n=r);return n}addBuildings(){let e=this.v,t=this.world,n=new U;n.name=`circuit-buildings`;let r=new X({color:13223356,roughness:.85}),i=new X({color:3816770,roughness:.6,metalness:.3}),a=new X({color:5988712,roughness:.5,metalness:.5}),o=[12597547,2908072,14211288],s=(e,t,n,r,i,a,o,s)=>{let c=new q(new J(e,t,n),r);return c.position.set(i,a,o),c.castShadow=!0,c.receiveShadow=!0,s.add(c),c},c=(e,r,i)=>{let a=this.frame(e),o=new U,s=a.x+a.lx*r*i,c=a.z+a.lz*r*i;return o.position.set(s,Q(t,s,c),c),o.rotation.y=Math.atan2(a.lx*r,a.lz*r),n.add(o),o},l=c(75,1,t.halfWidth+13);for(let e=0;e<9;e++){let t=.6+e*.55,n=e*.9;s(64,.55,.9,r,0,t-.27,n,l),s(62,.32,.42,new X({color:o[e%3],roughness:.6}),0,t+.16,n+.1,l)}s(68,.3,10.5,a,0,8.2,4.2,l);for(let e of[-32,-16,0,16,32])s(.3,8.2,.3,i,e,4.1,8.6,l);s(68,3.2,.3,r,0,1.6,8.8,l);let u=c(45,-1,t.halfWidth+15);s(56,6.2,12,r,0,3.1,0,u),s(58,.4,14,a,0,6.4,0,u);for(let e=0;e<10;e++)s(4.2,3.6,.15,i,-25+e*5.5,1.8,-6.05,u);s(56,1,.2,new X({color:9379101,roughness:.6}),0,4.8,-6.05,u),s(56,1,2.5,i,0,7.1,-4.5,u);let d=new Y(.36,.36,.24,14),f=new X({color:16777215,roughness:.9}),p=[],m=[14211288,12597547,2908072];for(let e of[318,372,800,880,1040,1470]){let n=this.frame(e);for(let e of[-1,1]){let r=e*(t.halfWidth+2.4);for(let e=0;e<4;e++){let i=n.x+n.lx*r+n.tx*e*.75,a=n.z+n.lz*r+n.tz*e*.75;if(this.clearOfTrack(i,a,1.2))for(let n=0;n<3;n++)p.push({x:i,y:Q(t,i,a)+.12+n*.24,z:a,c:m[(e+n)%3]})}}}let h=new Ii(d,f,Math.max(1,p.length)),g=new jn;p.forEach((e,t)=>{g.position.set(e.x,e.y,e.z),g.updateMatrix(),h.setMatrixAt(t,g.matrix),h.setColorAt(t,new W(e.c))}),h.count=p.length,h.castShadow=!0,h.name=`circuit-tyres`,e.stage.add(h),e.stage.add(n);let _=this.contactMaterial(),v=(n,r,i,a,o)=>{let s=new q(new zo(i,a),_);s.rotation.set(-Math.PI/2,o,0,`YXZ`),s.position.set(n,Q(t,n,r)+.04,r),s.renderOrder=1,s.name=`circuit-contact`,e.stage.add(s)};for(let e=0;e<p.length;e+=12){let t=p[e];v(t.x,t.z,3.2,4.6,0)}}addHills(){let{cx:e,cz:t}=this.centre(),n=[{r0:760,r1:1100,base:34,amps:[[3,16,.7],[7,10,2],[13,6,1.1],[29,3.5,.3],[61,2,1.7]],col:new W(4152892),top:new W(5600330)},{r0:1200,r1:1700,base:70,amps:[[2,30,2.4],[5,18,.2],[11,9,1.9],[23,4,.6]],col:new W(5927556),top:new W(7637658)}],r=[],i=[],a=[];for(let o of n){let n=r.length/3;for(let n=0;n<3;n++)for(let a=0;a<=360;a++){let s=a/360*Math.PI*2,c=n===0?o.r0:n===1?(o.r0+o.r1)/2:o.r1,l=e+Math.cos(s)*c,u=t+Math.sin(s)*c,d=o.base;for(let[e,t,n]of o.amps)d+=t*Math.sin(s*e+n);let f=n===0?-10:n===1?d:-12;r.push(l,f,u);let p=n===1?o.top:o.col;i.push(p.r,p.g,p.b)}for(let e=0;e<2;e++)for(let t=0;t<360;t++){let r=n+e*361+t,i=r+1,o=r+361,s=o+1;a.push(r,o,i,i,o,s)}}let o=new Lr;o.setAttribute(`position`,new K(r,3)),o.setAttribute(`color`,new K(i,3)),o.setIndex(a),o.computeVertexNormals();let s=new q(o,new X({vertexColors:!0,roughness:1,side:2}));s.name=`circuit-hills`,this.v.stage.add(s),this.v.camera.far=4e3,this.v.camera.updateProjectionMatrix(),this.v.eyeCam.far=4e3}groundFill=null;addGroundFill(){let e=this.v.terrainMesh;if(!e)return;e.geometry.computeBoundingBox();let t=e.geometry.boundingBox,{cx:n,cz:r}=this.centre(),i=new zo(6e3,6e3);i.rotateX(-Math.PI/2);let a=new q(i,new X({color:7311189,roughness:.96}));a.position.set(n,t.min.y-.2,r),a.receiveShadow=!0,a.name=`circuit-ground-fill`,this.groundFill=a,this.v.stage.add(a)}sky(){let e=this.v.dome;e&&(e.material=new Xo({side:1,depthWrite:!1,uniforms:{sunDir:{value:this.v.sunDir.clone()}},vertexShader:`varying vec3 vDir; void main(){ vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,fragmentShader:`
        varying vec3 vDir;
        uniform vec3 sunDir;
        ${zm}
        void main() {
          vec3 dir = normalize(vDir);
          float h = clamp(dir.y, 0.0, 1.0);
          vec3 horizon = vec3(0.52, 0.64, 0.78);
          vec3 zenith = vec3(0.05, 0.18, 0.52);
          vec3 col = mix(horizon, zenith, pow(smoothstep(0.0, 0.7, h), 0.8));
          float sd = max(dot(dir, normalize(sunDir)), 0.0);
          col += vec3(1.0, 0.93, 0.8) * (pow(sd, 900.0) * 2.0 + pow(sd, 6.0) * 0.18);
          if (dir.y > 0.01) {
            vec2 p = dir.xz / (dir.y + 0.18) * 1.6;
            float c = c2fbm(p) * 0.7 + c2fbm(p * 2.7 + 11.0) * 0.3;
            float cov = smoothstep(0.50, 0.64, c) * smoothstep(0.02, 0.16, dir.y);
            float shade = 0.78 + 0.22 * smoothstep(0.5, 0.75, c);
            col = mix(col, vec3(shade) * vec3(1.0, 0.99, 0.97), cov * 0.92);
          }
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `}),e.scale.setScalar(5))}lighting(){let e=this.v;e.sun.intensity=4.2,e.hemi.intensity=.3,e.sun.shadow.radius=3,e.renderer.toneMappingExposure=1;let t=new W(11124690);e.scene.fog=new zn(t,.0013),e.scene.background=t.clone()}roadMaterial(e,t,n,r){let i=this.v.roadMesh;if(!i)return;let a=this.world,o=i.geometry,s=o.getAttribute(`position`),c=new Float32Array(s.count),l=new Float32Array(s.count);for(let e=0;e<s.count;e++){let t=mp(a,s.getX(e),s.getZ(e));c[e]=t.lateral,l[e]=t.s}o.setAttribute(`aLat`,new G(c,1)),o.setAttribute(`aS`,new G(l,1));let u=i.material;u.map=e,u.normalMap=t,u.color.setRGB(1,1,1),u.roughness=.96,u.onBeforeCompile=e=>{e.uniforms.grassMap={value:n},e.uniforms.uHW={value:a.halfWidth},e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
attribute float aLat; attribute float aS; varying float vLat; varying float vS; varying vec2 vWXZ;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vLat = aLat; vS = aS; vWXZ = position.xz;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
uniform sampler2D grassNor; uniform sampler2D grassMap; uniform float uHW; varying float vLat; varying float vS; varying vec2 vWXZ;
`+zm+Rm).replace(`#include <map_fragment>`,`
          {
            vec2 uvA = vMapUv;
            vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * vMapUv * 0.73 + vec2(0.37, 0.11);
            float bn = smoothstep(0.35, 0.65, c2fbm(vWXZ * 0.035));
            vec4 asphalt = mix(texture2D(map, uvA), texture2D(map, uvB), bn);
            asphalt.rgb *= 0.86 + 0.28 * c2fbm(vWXZ * 0.012);
            diffuseColor *= asphalt;
          }
        `).replace(`#include <roughnessmap_fragment>`,`
          float roughnessFactor = roughness;
          {
            float fine = c2n(vWXZ * 3.1) * 0.5 + c2n(vWXZ * 0.7) * 0.5;
            roughnessFactor = clamp(roughness + (fine - 0.5) * 0.22 - 0.10, 0.55, 1.0);
            roughnessFactor = mix(roughnessFactor, 0.96, smoothstep(uHW + 0.9, uHW + 1.6, abs(vLat)));
          }
        `).replace(`#include <color_fragment>`,`
          #include <color_fragment>
          {
            float alat = abs(vLat);
            float wander = (c2fbm(vec2(vS * 0.012, 3.0)) - 0.5) * 3.2;
            float band = exp(-pow((vLat - wander) / 1.5, 2.0));
            float onRoad = 1.0 - smoothstep(uHW - 0.6, uHW + 0.1, alat);
            diffuseColor.rgb *= 1.0 - 0.16 * band * onRoad;
            float grass = smoothstep(uHW + 0.9, uHW + 1.6, alat);
            vec3 g = c2grass(vWXZ, grassMap);
diffuseColor.rgb = mix(diffuseColor.rgb, g, grass);
          }
        `)},u.onBeforeCompile=(e=>(t,n)=>{e(t,n),t.uniforms.grassNor={value:r},t.fragmentShader=t.fragmentShader.replace(`#include <normal_fragment_maps>`,`#ifdef USE_NORMALMAP_TANGENTSPACE
          vec3 mapN = texture2D( normalMap, vNormalMapUv ).xyz * 2.0 - 1.0;
          float gmix = smoothstep(uHW + 0.9, uHW + 1.6, abs(vLat));
          vec3 gN = texture2D(grassNor, vWXZ / 7.0).xyz * 2.0 - 1.0;
          mapN = mix(mapN, gN, gmix);
          mapN.xy *= normalScale;
          normal = normalize( tbn * mapN );
        #endif`)})(u.onBeforeCompile),u.customProgramCacheKey=()=>`circuit-v2-road`,u.needsUpdate=!0}grassMaterial(e,t){let n=this.v.terrainMesh;if(!n)return;let r=n.material;r.map=e,r.normalMap=t,r.color.setRGB(1,1,1),r.roughness=.96,r.onBeforeCompile=e=>{e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
varying vec2 vWXZ;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vWXZ = position.xz;`),e.uniforms.distMap={value:this.distTex},e.uniforms.distOrg={value:new B(this.distInfo.minX,this.distInfo.minZ)},e.uniforms.distScale={value:new B(this.distInfo.sx,this.distInfo.sz)},e.uniforms.uReach={value:this.world.halfWidth+this.world.shoulder+8-.3},e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
varying vec2 vWXZ;
uniform sampler2D distMap; uniform vec2 distOrg; uniform vec2 distScale; uniform float uReach;
`+zm+Rm).replace(`#include <clipping_planes_fragment>`,`#include <clipping_planes_fragment>
{ float dd = texture2D(distMap, (vWXZ - distOrg) * distScale).r * 63.75; if (dd < uReach) discard; }`).replace(`#include <map_fragment>`,`
          {
            vec4 texel = vec4(c2grass(vWXZ, map), 1.0);
            diffuseColor *= texel;
          }
        `)},r.customProgramCacheKey=()=>`circuit-v2-grass`,r.needsUpdate=!0}contactMaterial(){if(!this.contactTex){let e=document.createElement(`canvas`);e.width=e.height=128;let t=e.getContext(`2d`),n=t.createRadialGradient(64,64,8,64,64,62);n.addColorStop(0,`rgba(0,0,0,0.62)`),n.addColorStop(.6,`rgba(0,0,0,0.28)`),n.addColorStop(1,`rgba(0,0,0,0)`),t.fillStyle=n,t.fillRect(0,0,128,128),this.contactTex=new da(e)}return new $r({map:this.contactTex,transparent:!0,depthWrite:!1,polygonOffset:!0,polygonOffsetFactor:-2})}addContact(e){let t=new q(new zo(3.4,6.4),this.contactMaterial());t.rotation.x=-Math.PI/2,t.position.y=.03,t.renderOrder=1,t.name=`circuit-contact`,e.add(t)}},Vm=`/assets/space`,Hm=.52/.33,Um=[-.64,.1908,.744];function Wm(e){return e.id===`moon`||e.id===`europa`}var Gm={moon:{radius:1737400,sunE:1,sunI:15,exposure:.38,albedo:.095,tint:[1.03,1,.96],texSat:.3,fade:[2,12,.85,.8],texClamp:[.3,.35],craterStr:.4,texK:.3,rockAlbedo:.16,trackDark:.9,phot:{lunar:1,B0:1,h:.06,k:.68},ambient:.002,regolithTile:.45,craterTile:8,far:2700},europa:{radius:1560800,sunE:1/27.04,sunI:15,exposure:3.04,albedo:.58,tint:[1.04,1,.9],texSat:.4,fade:[10,60,.3,.3],texK:.55,craterStr:.3,texClamp:[.5,.6],nonIce:[.74,.62,.5],rockAlbedo:.7,trackDark:.9,phot:{lunar:0,B0:.5,h:.02,k:1},ambient:.002,regolithTile:2,craterTile:8,far:2600}};function Km(e){let t=Math.sin(e*127.1+311.7)*43758.5453;return t-Math.floor(t)}function qm(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function Jm(e,t,n){return new W().setRGB(e,t,n,Ue)}var Ym=`
  uniform vec3 uSunView;
  uniform float uLunar;
  uniform float uB0;
  uniform float uHh;
  uniform float uPhotK;
  uniform float uTrackDark;
  uniform float uMacro;
  uniform sampler2D uCraterNor;
  uniform float uCraterK;
  uniform sampler2D uLineae;
  uniform float uLinK;
  uniform vec3 uNonIce;
  uniform float uSat;
  uniform float uFadeA;
  uniform float uFadeB;
  uniform float uFadeTex;
  uniform float uFadeNor;
  uniform float uTexK;
  uniform float uCraterStr;
  uniform float uTexLo;
  uniform float uTexHi;
  float spFd = 0.0;
  varying vec2 vWorldXZ;
  varying vec3 vLane;
  float spHash(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
  float spNoise(vec2 p) {
    vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);
    float a = spHash(i), b = spHash(i + vec2(1.0, 0.0)), c = spHash(i + vec2(0.0, 1.0)), d = spHash(i + vec2(1.0, 1.0));
    return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
  }
  // lunar-Lambert reflectance relative to Lambert: r = 2 L mu0 / (mu0 + mu) + (1 - L) mu0, returned divided by mu0
  float photFactor(vec3 n, vec3 l, vec3 v) {
    float mu0 = max(dot(n, l), 0.0);
    float mu = max(dot(n, v), 0.02);
    float cg = clamp(dot(l, v), -1.0, 1.0);
    float g = acos(cg);
    float gd = degrees(g);
    float L = uLunar * clamp(1.0 - 0.019 * gd + 2.42e-4 * gd * gd - 1.46e-6 * gd * gd * gd, 0.0, 1.0);
    float f = 2.0 * L / (mu0 + mu) + (1.0 - L);
    float B = 1.0 + uB0 / (1.0 + tan(min(g, 3.0) * 0.5) / uHh);
    return f * B * uPhotK;
  }
  // wheel tracks of earlier traverses in the lane (vLane.x = lateral, y = along, z = 1 on the route ribbon)
  float trackMask() {
    if (vLane.z < 0.5) return 0.0;
    float lat = vLane.x;
    float s = vLane.y;
    float m = 0.0;
    for (int k = 0; k < 3; k++) {
      float fk = float(k);
      float off = (fk - 1.0) * 1.15 + 0.35 * sin(s * (0.011 + fk * 0.004) + fk * 2.1);
      for (int w = 0; w < 2; w++) {
        float c = off + (float(w) * 2.0 - 1.0) * 0.915;
        float d = abs(lat - c);
        m = max(m, (1.0 - smoothstep(0.08, 0.14, d)) * (0.55 + 0.45 * spNoise(vec2(s * 0.7, fk * 7.0 + float(w)))));
      }
    }
    return m;
  }
`;function Xm(e,t,n,r,i,a=!0){let o={uSunView:{value:new V},uLunar:{value:t.phot.lunar},uB0:{value:t.phot.B0},uHh:{value:t.phot.h},uPhotK:{value:t.phot.k},uTrackDark:{value:a?t.trackDark:1},uMacro:{value:1},uCraterNor:{value:r},uCraterK:{value:r?1/t.craterTile:0},uLineae:{value:null},uLinK:{value:0},uNonIce:{value:new V(1,1,1)},uSat:{value:t.texSat},uFadeA:{value:t.fade[0]},uFadeB:{value:t.fade[1]},uFadeTex:{value:t.fade[2]},uFadeNor:{value:t.fade[3]},uTexK:{value:t.texK},uCraterStr:{value:t.craterStr},uTexLo:{value:t.texClamp[0]},uTexHi:{value:t.texClamp[1]}};return e.onBeforeCompile=e=>{Object.assign(e.uniforms,o),e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
attribute vec3 aLane;
varying vec2 vWorldXZ;
varying vec3 vLane;`).replace(`#include <worldpos_vertex>`,`#include <worldpos_vertex>
vWorldXZ = (modelMatrix * vec4(transformed, 1.0)).xz;
vLane = aLane;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
`+Ym).replace(`#include <map_fragment>`,`spFd = smoothstep(uFadeA, uFadeB, length(vViewPosition));
         #ifdef USE_MAP
         {
           // anti-tiling: the photo tile blended with a rotated, rescaled copy of itself on a world-space noise mask
           vec2 uvB = mat2(0.8, -0.6, 0.6, 0.8) * vMapUv * 0.43 + vec2(0.37, 0.71);
           float nB = smoothstep(0.3, 0.7, spNoise(vWorldXZ * 0.21 + 3.0));
           vec4 tA = texture2D(map, vMapUv);
           vec4 tB = texture2D(map, uvB);
           vec4 tx = mix(tA, tB, nB);
           // film scans carry their colour cast: keep uSat of the chroma, and let the tile's pebble-scale contrast die
           // out with distance (a 0.45 m tile seen at 20 m is sub-pixel noise in a real photograph, not gravel)
           float lm = dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722));
           // the bootprint photo has its own cast shadows and glints baked in (low sun): soft-limit them to about 0.6-1.45 x the tile mean (tanh, no plateaus)
           // so the scene's own sun does the shading (otherwise every pebble has two shadows, one of them in the wrong direction)
           float rl = lm / 0.214 - 1.0;
           rl = rl > 0.0 ? uTexHi * tanh(rl / uTexHi) : -uTexLo * tanh(-rl / uTexLo);
           tx.rgb *= (1.0 + rl) / max(lm / 0.214, 1e-3);
           lm = dot(tx.rgb, vec3(0.2126, 0.7152, 0.0722));
           tx.rgb = mix(vec3(lm), tx.rgb, uSat);
           tx.rgb = mix(vec3(0.214), tx.rgb, uTexK);
           tx.rgb = mix(tx.rgb, vec3(0.214), uFadeTex * spFd);
           diffuseColor *= tx;
         }
         #endif
         {
           // macro albedo variation (breaks the photo tile; +-7 %) and the darker disturbed regolith of wheel tracks
           float mac = 0.93 + 0.14 * (spNoise(vWorldXZ * 0.045) * 0.6 + spNoise(vWorldXZ * 0.17) * 0.4);
           diffuseColor.rgb *= mix(1.0, mac, uMacro);
           // soil grain: +-5 % at 1-3 cm (Apollo soil is fine-grained and low contrast at 1-6 m); fades with distance like the tile
           diffuseColor.rgb *= mix(1.0, 0.95 + 0.1 * (spNoise(vWorldXZ * 37.0) * 0.5 + spNoise(vWorldXZ * 131.0) * 0.5), uMacro * (1.0 - spFd));
           diffuseColor.rgb *= mix(1.0, uTrackDark, trackMask());
           if (uLinK > 0.0) {
             // Europa: patchy reddish-brown non-ice material (ice / non-ice mask from Galileo SSI colour, PIA01127)
             float m = texture2D(uLineae, vWorldXZ * uLinK).r;
             diffuseColor.rgb *= mix(vec3(1.0), uNonIce, smoothstep(0.3, 0.9, m) * 0.75);
           }
         }`).replace(`#include <normal_fragment_maps>`,`${Ac.normal_fragment_maps.replace(/normalScale/g,`(normalScale * (1.0 - uFadeNor * spFd))`)}
         if (uCraterK > 0.0) {
           // sub-metre craterlets (equilibrium population, make_space_assets.py), UDN-blended on top of the photo normal
           vec3 cn = texture2D(uCraterNor, vWorldXZ * uCraterK).xyz * 2.0 - 1.0;
           cn.xy *= uCraterStr * (1.0 - 0.5 * spFd);
           #ifdef USE_NORMALMAP_TANGENTSPACE
           normal = normalize(normal + tbn * vec3(cn.xy, 0.0));
           #endif
         }`).replace(`#include <lights_fragment_end>`,`#include <lights_fragment_end>
         reflectedLight.directDiffuse *= photFactor(normal, normalize(uSunView), normalize(vViewPosition));`)},e.customProgramCacheKey=()=>i,e.userData.phot=o,e=>{e.onBeforeRender=(e,t,r)=>{o.uSunView.value.copy(n).transformDirection(r.matrixWorldInverse)}}}function Zm(e,t){let n=new U,r=new X({color:12895944,metalness:.15,roughness:.55}),i=new X({color:10132896,metalness:.1,roughness:.6}),a=new X({color:9345186,metalness:.05,roughness:.55,side:2}),o=new X({color:15263456,metalness:0,roughness:.7}),s=new X({color:13148240,metalness:.3,roughness:.45}),c=new X({color:1579291,metalness:.2,roughness:.6}),l=new X({color:new W(e).lerp(new W(10134704),.55),roughness:.8}),u=new X({color:16777215,map:t,metalness:.1,roughness:.6,side:2}),d=new X({color:2105376,emissive:0}),f=(e,t=n)=>(e.castShadow=!0,e.receiveShadow=!0,t.add(e),e),p=(e,t,n,r,i,a,o,s)=>{let c=f(new q(new J(e,t,n),r),s);return c.position.set(i,a,o),c},m=(e,t,n,r,i)=>{let a=e.distanceTo(t),o=f(new q(new Y(n,n,a,8),r),i);return o.position.copy(e).add(t).multiplyScalar(.5),o.quaternion.setFromUnitVectors(new V(0,1,0),t.clone().sub(e).normalize()),o},h=(e,t,n)=>new V(e,t,n),g=.409,_=.23,v=2.29/2;p(1.14,.05,2.6,i,0,.4,0);for(let e of[-1,1])m(h(e*.6,.46,-1.45),h(e*.6,.46,1.45),.025,r);for(let e of[-1.45,-.55,.45,1.45])m(h(-.6,.46,e),h(.6,.46,e),.022,r);p(1,.22,.62,o,0,.56,-1.12),p(.42,.08,.4,s,-.25,.71,-1.2),p(.36,.26,.24,o,.38,.8,-1.38),m(h(.38,.93,-1.42),h(.48,.86,-1.46),.018,r);let y=f(new q(new ha(.11,.55,12,1,!0),o));y.position.set(.5,.84,-1.46),y.rotation.x=-1.45,p(.14,.12,.2,c,0,.78,-1.5),m(h(-.42,.7,-1.38),h(-.42,1.28,-1.38),.012,r),p(.5,.32,.12,c,0,.98,-.62),p(.5,.06,.16,r,0,1.14,-.6),m(h(0,.5,-.1),h(0,.86,-.12),.02,c),p(.12,.03,.03,c,0,.87,-.12);for(let e of[-1,1]){let t=e*.33;p(.44,.03,.44,l,t,.64,.15);let n=p(.42,.34,.015,l,t,.86,.4);n.rotation.x=-.25,m(h(t-.22,.45,.36),h(t-.22,1.04,.46),.014,r),m(h(t+.22,.45,.36),h(t+.22,1.04,.46),.014,r),m(h(t-.22,1.04,.46),h(t+.22,1.04,.46),.014,r),m(h(t-.22,.62,-.07),h(t-.22,.62,.37),.012,r),m(h(t+.22,.62,-.07),h(t+.22,.62,.37),.012,r),p(.4,.02,.28,i,t,.46,-.45)}p(1,.36,.5,i,0,.66,1.15),p(.9,.06,.45,o,0,.87,1.15);let b=[],x=[],S=new Y(g,g,_,40,1,!0);S.rotateZ(Math.PI/2);let C=new Vo(g*.66,.018,6,28);C.rotateY(Math.PI/2);let w=new Y(.12,.14,_*.8,14);w.rotateZ(Math.PI/2);let T=new Y(.469,.469,.33,20,1,!0,-1.25,2.5);T.rotateZ(Math.PI/2);for(let e of[-1,1])for(let t of[-1,1]){let o=t<0,s=new U;s.position.set(e*.915,g,t*v),n.add(s);let c=new q(S,u);c.castShadow=!0,c.receiveShadow=!0,f(new q(w,r),c);for(let e of[-1,1]){let t=f(new q(C,i),c);t.position.x=e*_*.3;for(let t=0;t<4;t++){let n=p(.014,g*1.32,.04,r,e*_*.3,0,0,c);n.rotation.x=t*Math.PI/4}}s.add(c),b.push(c),o&&x.push(s);let l=f(new q(T,a),s);l.rotation.x=-Math.PI/2;for(let n of[-.06,.08])m(h(e*.58,.46+n,t*.9650000000000001),h(e*.775,g+n,t*v),.02,r)}return n.traverse(e=>{let t=e;t.isMesh&&(t.castShadow=!0)}),{group:n,wheels:b,steered:x,lampMat:d,brakeMats:[],spinPerMetre:1/g}}var Qm=null;function $m(){if(Qm)return Qm;let e=()=>{let e=document.createElement(`canvas`);return e.width=512,e.height=512,e},n=e(),r=e(),i=e(),a=n.getContext(`2d`),o=r.getContext(`2d`),s=i.getContext(`2d`),c=a.createImageData(512,512),l=o.createImageData(512,512),u=s.createImageData(512,512),d=(e,t,n,r)=>{let i=e*n,a=t*n,o=Math.floor(i),s=Math.floor(a),c=i-o,l=a-s,u=c*c*(3-2*c),d=l*l*(3-2*l),f=(o%n+n)%n,p=(f+1)%n,m=(s%n+n)%n,h=(m+1)%n,g=(e,t)=>Km(e*127.1+t*311.7+r*74.7),_=g(f,m),v=g(p,m),y=g(f,h),b=g(p,h);return _+(v-_)*u+(y-_)*d+(_-v-y+b)*u*d};for(let e=0;e<512;e++)for(let t=0;t<512;t++){let n=t/512,r=e/512,i=d(n,r,6,1)*.55+d(n,r,14,2)*.3+d(n,r,32,3)*.15,a=1-Math.abs(d(n,r,8,4)*2-1),o=1-Math.abs(d(n,r,20,5)*2-1),s=a**5*.75+o**6*.45,f=d(n*.6+i*.18,r*2.2+i*.12,8,6),p=Math.max(0,Math.min(1,(f-.58)*3.2)),m=.78+.18*i,h=.82+.15*i,g=.86+.13*i;m=m*(1-s*.42)+.42*s*.42,h=h*(1-s*.34)+.5*s*.34,g=g*(1-s*.24)+.6*s*.24,m=m*(1-p*.55)+.56*p*.55,h=h*(1-p*.62)+.41*p*.62,g=g*(1-p*.7)+.3*p*.7;let _=(e*512+t)*4;c.data[_]=Math.round(Math.min(1,Math.max(0,m))*255),c.data[_+1]=Math.round(Math.min(1,Math.max(0,h))*255),c.data[_+2]=Math.round(Math.min(1,Math.max(0,g))*255),c.data[_+3]=255;let v=Math.min(1,Math.max(0,.5+(i-.5)*.7-s*.55+p*.18)),y=Math.round(v*255);l.data[_]=l.data[_+1]=l.data[_+2]=y,l.data[_+3]=255;let b=Math.min(1,Math.max(.22,.32+i*.32+p*.26-s*.14)),x=Math.round(b*255);u.data[_]=u.data[_+1]=u.data[_+2]=x,u.data[_+3]=255}a.putImageData(c,0,0),o.putImageData(l,0,0),s.putImageData(u,0,0);let f=(e,n)=>{let r=new da(e);return r.wrapS=t,r.wrapT=t,r.anisotropy=4,r.colorSpace=n?He:``,r};return Qm={map:f(n,!0),bumpMap:f(r,!1),roughnessMap:f(i,!1)},Qm}function eh(e){let t=qm(409+e*131),n=new Io(.5,2),r=n.attributes.position,i=[];for(let e=0;e<5;e++){let e=t()*Math.PI*2,n=(t()*2-1)*.85,r=Math.sqrt(Math.max(0,1-n*n));i.push({nx:Math.cos(e)*r,ny:n,nz:Math.sin(e)*r,cut:.24+t()*.16,str:.55+t()*.35})}let a=.85+t()*.35,o=.72+t()*.34,s=.82+t()*.38;for(let t=0;t<r.count;t++){let n=r.getX(t),c=r.getY(t),l=r.getZ(t);for(let e of i){let t=n*e.nx+c*e.ny+l*e.nz;if(t>e.cut){let r=(t-e.cut)*e.str;n-=e.nx*r,c-=e.ny*r,l-=e.nz*r}}let u=Math.hypot(n,c,l)||1,d=n/u,f=c/u,p=l/u,m=(Km(Math.round(d*29)*17+Math.round(f*29)*31+Math.round(p*29)*47+e*97)-.5)*.16,h=Math.sin(c*14+e*2.1)*.035,g=1+m+h;r.setXYZ(t,n*g*a,c*g*o,l*g*s)}let c=n.index?n.toNonIndexed():n;c!==n&&n.dispose(),c.computeVertexNormals();let l=c.attributes.position,u=c.attributes.normal,d=new Float32Array(l.count*2);for(let e=0;e<l.count;e++){let t=l.getX(e),n=l.getY(e),r=l.getZ(e),i=Math.abs(u.getX(e)),a=Math.abs(u.getY(e)),o=Math.abs(u.getZ(e));a>=i&&a>=o?(d[e*2]=t*1.4+.5,d[e*2+1]=r*1.4+.5):i>=o?(d[e*2]=r*1.4+.5,d[e*2+1]=n*1.4+.5):(d[e*2]=t*1.4+.5,d[e*2+1]=n*1.4+.5)}return c.setAttribute(`uv`,new G(d,2)),c}var th=null;function nh(){if(th)return th;let e=document.createElement(`canvas`),n=document.createElement(`canvas`);e.width=n.width=256,e.height=n.height=256;let r=e.getContext(`2d`),i=n.getContext(`2d`),a=r.createImageData(256,256),o=i.createImageData(256,256);for(let e=0;e<256;e++)for(let t=0;t<256;t++){let n=t/18,r=e/18,i=Math.floor(n),s=Math.floor(r),c=+(n-i+(r-s)>1),l=Km(i*37.1+s*91.7+c*19.3),u=Km(Math.floor(t/6)*13.7+Math.floor(e/6)*29.3),d=.65+.25*l+.1*u,f=(e*256+t)*4;a.data[f]=Math.round(Math.min(1,.92*d)*255),a.data[f+1]=Math.round(Math.min(1,.68*d)*255),a.data[f+2]=Math.round(Math.min(1,.18*d)*255),a.data[f+3]=255;let p=Math.round(Math.min(1,Math.max(0,.2+.6*l+.2*u))*255);o.data[f]=o.data[f+1]=o.data[f+2]=p,o.data[f+3]=255}r.putImageData(a,0,0),i.putImageData(o,0,0);let s=(e,n)=>{let r=new da(e);return r.wrapS=t,r.wrapT=t,r.repeat.set(3,3),r.colorSpace=n?He:``,r};return th={map:s(e,!0),bumpMap:s(n,!1)},th}function rh(e){let t=new U,n=nh(),r=new X({color:16767074,map:n.map,bumpMap:n.bumpMap,bumpScale:.04,metalness:.28,roughness:.36}),i=new X({color:15594232,metalness:.05,roughness:.32}),a=new X({color:11713220,metalness:.25,roughness:.4}),o=new X({color:5791850,metalness:.22,roughness:.5}),s=new X({color:4343631,metalness:.18,roughness:.55}),c=new X({color:new W(e).lerp(new W(16777215),.18),metalness:.35,roughness:.42}),l=new X({color:1057848,metalness:.85,roughness:.12}),u=new X({color:2105376,emissive:0}),d=new X({color:4460560,emissive:1705220,emissiveIntensity:.35,roughness:.35}),f=(e,n=t)=>(e.castShadow=!0,e.receiveShadow=!0,n.add(e),e),p=(e,t,n,r,i,a,o,s)=>{let c=f(new q(new J(e,t,n),r),s);return c.position.set(i,a,o),c},m=(e,t,n,r,i)=>{let a=e.distanceTo(t),o=f(new q(new Y(n,n,a,10),r),i);return o.position.copy(e).add(t).multiplyScalar(.5),o.quaternion.setFromUnitVectors(new V(0,1,0),t.clone().sub(e).normalize()),o},h=(e,t,n)=>new V(e,t,n);p(1.16,.42,2.1,r,0,.72,.02);let g=p(1.04,.34,.36,r,0,.7,-1.16);g.rotation.x=.22,p(1.08,.36,.24,o,0,.72,1.14),p(1.12,.05,1.88,i,0,.955,0);for(let e of[-1,1])p(.05,.24,1.72,i,e*.605,.75,0),p(.06,.065,1.92,c,e*.6,.91,0);p(.76,.12,2.45,o,0,.47,0);let _=new U;_.position.set(0,.88,1.38),_.rotation.x=-.52,t.add(_);let v=f(new q(new Y(.14,.16,.68,16),s),_);v.rotation.x=Math.PI/2;for(let e=0;e<8;e++){let t=e*Math.PI/4,n=f(new q(new J(.018,.14,.62),o),_);n.position.set(Math.cos(t)*.19,Math.sin(t)*.19,0),n.rotation.z=t+Math.PI/2}for(let e of[-1,1])m(h(e*.24,.62,1.18),h(e*.14,.82,1.42),.022,a);let y=new U;y.position.set(-.32,1.05,.56),y.rotation.set(-.32,.25,.15),t.add(y);let b=f(new q(new Y(.36,.06,.09,24,1,!0),i),y);b.rotation.x=Math.PI,f(new q(new Y(.025,.025,.16,10),a),y).position.y=.06,m(h(-.32,.96,.56),h(-.32,1.05,.56),.025,a),p(.46,.11,.14,i,0,1.07,-.84),p(.42,.06,.15,o,0,1.07,-.85);for(let e of[-1,1]){let t=f(new q(new Y(.032,.032,.04,14),l));t.rotation.x=Math.PI/2,t.position.set(e*.14,1.07,-.93),m(h(e*.16,.96,-.84),h(e*.16,1.03,-.84),.018,a)}m(h(.36,.96,.52),h(.36,1.22,.52),.01,a);let x=f(new q(new Y(.045,.02,.36,12),a));x.position.set(.28,.42,-1.24),x.rotation.x=.25,p(.72,.06,.04,d,0,.91,1.26),p(.16,.05,.04,u,0,.84,1.26);let S=.34,C=.28,w=[-1.4,0,1.4],T=[],E=[],D=new Y(S,S,C,24);D.rotateZ(Math.PI/2);let O=new Y(S*.46,S*.46,.30000000000000004,14);O.rotateZ(Math.PI/2);let k=new Vo(S*.82,.022,8,24);k.rotateY(Math.PI/2);let A=new J(C*.96,.028,.036);for(let e of[-1,1]){let n=.62,i=-.35;m(h(e*.56,n,i),h(e*.66,S,-1.4),.028,a),m(h(e*.56,n,i),h(e*.64,.56,.58),.028,a),m(h(e*.64,.56,.58),h(e*.66,S,0),.024,a),m(h(e*.64,.56,.58),h(e*.66,S,1.4),.024,a),f(new q(new Y(.055,.055,.1,12),r)).position.set(e*.58,n,i);for(let n of w){let r=n<-.5,i=new U;i.position.set(e*.8,S,n),t.add(i);let s=new U;f(new q(D,o),s),f(new q(O,a),s);for(let e of[-1,1]){let t=f(new q(k,a),s);t.position.x=C*.45*e}for(let e=0;e<16;e++){let t=e*Math.PI*2/16,n=f(new q(A,a),s);n.position.set(0,Math.cos(t)*.35000000000000003,Math.sin(t)*.35000000000000003),n.rotation.x=-t}i.add(s),T.push(s),r&&E.push(i)}}return{group:t,wheels:T,steered:E,lampMat:u,brakeMats:[d],spinPerMetre:1/S}}var ih=new WeakMap,ah=class{v;world;look;moon;sunDir;gone=!1;groundDone=!1;skyDone=!1;rocksDone=!1;groundMats=[];iceMat=null;dust=new Map;dustMat=null;tyre=null;constructor(e,t){this.v=e,this.world=t,this.moon=t.id===`moon`,this.look=this.moon?Gm.moon:Gm.europa,this.sunDir=new V(t.sun[0],t.sun[1],t.sun[2]).normalize()}dispose(){this.gone=!0;let e=this.v.sun.shadow;e.camera.left=-55,e.camera.right=55,e.camera.top=55,e.camera.bottom=-55,e.camera.updateProjectionMatrix(),e.mapSize.x!==1024&&(e.mapSize.set(1024,1024),e.map?.dispose(),e.map=null)}stale(){return this.gone||this.v.world!==this.world}ready(){let e=!this.moon||!!this.tyre;return this.groundDone&&this.skyDone&&this.rocksDone&&e}build(){let e=this.v,t=this.look,n=t.sunI*t.sunE;e.scene.background=new W(0,0,0),e.scene.fog=null,e.scene.environment=null,e.scene.environmentIntensity=0,e.renderer.toneMappingExposure=t.exposure,e.sun.color.set(this.world.sunColor),e.sun.intensity=n,e.sunDir.copy(this.sunDir);let r=Math.max(.05,this.sunDir.y),i=t.albedo*n*r;e.hemi.color.setRGB(0,0,0),e.hemi.groundColor.copy(Jm(i*t.tint[0],i*t.tint[1],i*t.tint[2])),e.hemi.intensity=1;let a=new oc(16777215,n*t.ambient);a.name=`space-ambient`,e.stage.add(a),e.eyeShadows=!0,e.eyeRenderer&&(e.eyeRenderer.shadowMap.enabled=!0);let o=e.sun.shadow;o.radius=1,o.mapSize.set(2048,2048),o.map?.dispose(),o.map=null,o.camera.left=-24,o.camera.right=24,o.camera.top=24,o.camera.bottom=-24,o.camera.updateProjectionMatrix(),o.bias=-3e-4,o.normalBias=.09;for(let t of[e.camera,e.eyeCam])t.far=3200,t.updateProjectionMatrix();this.buildSky(),this.buildGround(),this.moon||this.iceMaterial()}buildSky(){let e=this.v,n=new q(new Bo(520,16,8),new $r({color:0,side:1,depthWrite:!1,toneMapped:!1}));n.frustumCulled=!1,n.renderOrder=-1,e.dome=n,e.scene.add(n);let r=this.look,i=470*Math.tan(.533/(this.moon?1:5.2)*Math.PI/360),a=new q(new Bo(Math.max(i,.45),16,8),new $r({color:Jm(60,58,55),depthTest:!1,depthWrite:!1}));a.position.copy(this.sunDir).multiplyScalar(470),a.renderOrder=-.9,a.frustumCulled=!1,n.add(a);let o=this.world.sky,s=this.moon?Um:o.dir,c=new V(s[0],s[1],s[2]).normalize(),l=470*Math.tan(o.diameterDeg*Math.PI/360),u=(this.moon?7:8)*Math.PI/180,d=new V(0,Math.sin(u),-Math.cos(u)),f=c.clone().negate(),p=d.clone().sub(f.clone().multiplyScalar(d.dot(f))).normalize(),m=new V().crossVectors(p,f).normalize(),h={map:{value:null},uSun:{value:this.sunDir.clone()},uF:{value:f},uN:{value:this.moon?p:d.clone().normalize()},uE:{value:m},uK:{value:r.sunI*r.sunE/Math.PI},uLon0:{value:this.moon?0:2.15},uAlb:{value:Hm}},g=new Xo({uniforms:h,depthTest:!1,depthWrite:!1,vertexShader:`
        varying vec3 vN;
        void main() {
          vN = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }`,fragmentShader:this.moon?`
        // Earth: the Apollo 17 full-disc photograph (AS17-148-22727, phase ~0) mapped orthographically onto the hemisphere
        // that faces the Moon, de-lit (photo / max(cos, 0.3)) and re-lit by the real sun direction (85 % lit gibbous).
        uniform sampler2D map; uniform vec3 uSun; uniform vec3 uF; uniform vec3 uN; uniform vec3 uE; uniform float uK;
        varying vec3 vN;
        void main() {
          vec3 n = normalize(vN);
          float mu = dot(n, uF);
          vec2 uv = vec2(dot(n, uE), dot(n, uN)) * 0.5 + 0.5;
          vec3 photo = texture2D(map, vec2(uv.x, uv.y)).rgb;
          vec3 alb = photo * 0.85 / max(mu, 0.3);
          float mu0 = max(dot(n, uSun), 0.0);
          gl_FragColor = vec4(alb * mu0 * uK * step(0.0, mu), 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`:`
        // Jupiter: Cassini ISS global map (PIA07782), pole along Europa's spin axis (tidally locked, ~0 obliquity, so
        // Jupiter's equator is Europa's orbital plane), Minnaert limb darkening k = 0.9, lit by the sun (85 % lit).
        uniform sampler2D map; uniform vec3 uSun; uniform vec3 uF; uniform vec3 uN; uniform vec3 uE; uniform float uK; uniform float uLon0; uniform float uAlb;
        varying vec3 vN;
        void main() {
          vec3 n = normalize(vN);
          vec3 e0 = normalize(uF - uN * dot(uF, uN));
          vec3 e1 = cross(uN, e0);
          float lat = asin(clamp(dot(n, uN), -1.0, 1.0));
          float lon = atan(dot(n, e1), dot(n, e0)) + uLon0;
          vec2 uv = vec2(fract(lon / 6.28318 + 0.5), 0.5 + lat / 3.14159);
          vec3 alb = texture2D(map, uv).rgb * uAlb;
          float mu0 = max(dot(n, uSun), 0.0);
          float mu = max(dot(n, uF), 0.02);
          float minn = pow(mu0, 0.9) * pow(mu, -0.1);
          gl_FragColor = vec4(alb * minn * uK, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }`}),_=new q(new Bo(l,64,48),g);_.position.copy(c).multiplyScalar(470),_.renderOrder=-.8,_.frustumCulled=!1,n.add(_);let v=this.moon?`${Vm}/moon/earth_disc.jpg`:`${Vm}/europa/jupiter.jpg`;new Rs().loadAsync(v).then(r=>{r.colorSpace=He,r.anisotropy=4,this.moon||(r.wrapS=t),!(this.stale()||e.dome!==n)&&(h.map.value=r,this.skyDone=!0)}).catch(e=>console.warn(`space sky`,e))}buildGround(){let e=this.world,t=this.look,n=performance.now(),r=e.samples,i=r.length,a=[];{let e=[],t=0;for(;t<22;)e.push(t),t+=t<9?.3:.3+(t-9)*.035;e.push(22);for(let t=e.length-1;t>0;t--)a.push(-e[t]);for(let t of e)a.push(t)}let o=a.length,s=i*6,c=new Float32Array(s*o*3),l=new Float32Array(s*o*3),u=new Float32Array(s*o*3);for(let t=0;t<s;t++){let n=Math.floor(t/6),s=t%6/6,d=r[n],f=r[(n+1)%i],p=n+1===i?d.s+Math.hypot(f.x-d.x,f.z-d.z):f.s,m=d.x+(f.x-d.x)*s,h=d.z+(f.z-d.z)*s,g=d.lx+(f.lx-d.lx)*s,_=d.lz+(f.lz-d.lz)*s,v=Math.hypot(g,_)||1;g/=v,_/=v;let y=d.s+(p-d.s)*s;for(let n=0;n<o;n++){let r=a[n],i=m+g*r,s=h+_*r,d=t*o+n;c[d*3]=i,c[d*3+1]=Q(e,i,s),c[d*3+2]=s,l[d*3]=r,l[d*3+1]=y,l[d*3+2]=+(Math.abs(r)<e.halfWidth+.6),this.albedoAt(i,s,u,d)}}let d=[];for(let e=0;e<s;e++){let t=(e+1)%s;for(let n=0;n<o-1;n++){let r=e*o+n,i=t*o+n;d.push(r,i,r+1,r+1,i,i+1)}}let f=1/0,p=-1/0,m=1/0,h=-1/0;for(let e of r)f=Math.min(f,e.x),p=Math.max(p,e.x),m=Math.min(m,e.z),h=Math.max(h,e.z);f-=90,p+=90,m-=90,h+=90;let g=Math.ceil((p-f)/1)+1,_=Math.ceil((h-m)/1)+1,v=new Float32Array(g*_*3),y=new Float32Array(g*_*3),b=new Float32Array(g*_*3);for(let t=0;t<_;t++)for(let n=0;n<g;n++){let r=f+n*1,i=m+t*1,a=t*g+n;v[a*3]=r,v[a*3+1]=Q(e,r,i),v[a*3+2]=i,y[a*3]=99,this.albedoAt(r,i,b,a)}let x=[];for(let t=0;t<_-1;t++)for(let n=0;n<g-1;n++){if(mp(e,f+(n+.5)*1,m+(t+.5)*1).dist<20.8)continue;let r=t*g+n;x.push(r,r+g,r+1,r+1,r+g,r+g+1)}let S=(f+p)/2,C=(m+h)/2,w=this.farRelief(S,C,f,p,m,h),T=Math.min(p-f,h-m)/2-4,E=[];for(let e=T;e<t.far;e*=1.03)E.push(e);E.push(t.far);let D=1440,O=new Float32Array(E.length*D*3),k=new Float32Array(E.length*D*3),A=new Float32Array(E.length*D*3),ee=(e,t,n)=>e>f+n&&e<p-n&&t>m+n&&t<h-n;for(let n=0;n<E.length;n++)for(let r=0;r<D;r++){let i=r/D*Math.PI*2,a=S+Math.cos(i)*E[n],o=C+Math.sin(i)*E[n],s=n*D+r,c=Q(e,a,o);if(!ee(a,o,0)){let e=Math.max(f-a,0,a-p),n=Math.max(m-o,0,o-h),r=Math.hypot(e,n),i=this.moon?Math.min(1,r/40):Nt.smoothstep(r,0,400);c+=w(a,o)*i-r*r/(2*t.radius)}O[s*3]=a,O[s*3+1]=c,O[s*3+2]=o,k[s*3]=99,this.albedoAt(a,o,A,s)}let te=[];for(let e=0;e<E.length-1;e++)for(let t=0;t<D;t++){let n=(t+1)%D,r=(t+.5)/D*Math.PI*2,i=(E[e]+E[e+1])/2,a=t/D*Math.PI*2,o=(t+1)/D*Math.PI*2,s=(e,t)=>ee(S+Math.cos(e)*t,C+Math.sin(e)*t,1.5);if(s(a,E[e])&&s(o,E[e])&&s(a,E[e+1])&&s(o,E[e+1])&&ee(S+Math.cos(r)*i,C+Math.sin(r)*i,1.5))continue;let c=e*D+t,l=e*D+n;te.push(c,l,c+D,l,l+D,c+D)}let ne=(e,t,n,r,i,a)=>{let o=new Lr;o.setAttribute(`position`,new G(e,3)),o.setAttribute(`aLane`,new G(t,3)),o.setAttribute(`color`,new G(n,3));let s=new Float32Array(e.length/3*2);for(let t=0;t<e.length/3;t++)s[t*2]=e[t*3]/i,s[t*2+1]=e[t*3+2]/i;o.setAttribute(`uv`,new G(s,2)),o.setIndex(r),o.computeVertexNormals();let{mat:c,hook:l}=this.groundMaterial(a===`space-far`),u=new q(o,c);return l(u),u.receiveShadow=!0,u.castShadow=a!==`space-far`,u.name=a,u.frustumCulled=a!==`space-far`,this.v.stage.add(u),u},j=ne(c,l,u,d,t.regolithTile,`space-ribbon`);ne(v,y,b,x,t.regolithTile,`space-grid`),ne(O,k,A,te,t.regolithTile,`space-far`),this.v.roadMesh=j,this.v.terrainMesh=j,window.__spaceGround={ms:Math.round(performance.now()-n),verts:(c.length+v.length+O.length)/3}}albedoAt(e,t,n,r){let i=this.world,a=1,o=1,s=1,c=i.reliefHash?.get(Math.floor(e/16)*8192+Math.floor(t/16));if(this.moon){let n=0;if(c)for(let r of c){let a=i.relief[r];if(a.kind!==`crater`)continue;let o=Math.max(0,(a.d/(2*a.r)-.04)/.16);if(o<.55)continue;let s=Math.hypot(e-a.x,t-a.z)/a.r;s>3||(n=Math.max(n,o*o*(s<1?.2:.2*Math.max(0,(3-s)/2))))}a=o=s=1+n}else{let n=0;if(c)for(let r of c){let a=i.relief[r];if(a.kind!==`ridge`)continue;let o=e-a.x,s=t-a.z,c=o*a.dx+s*a.dz;if(Math.abs(c)>a.len)continue;let l=Math.abs(-o*a.dz+s*a.dx)/a.w,u=l>.9&&l<2.2?1-Math.abs(l-1.5)/.7:0,d=a.dbl&&l<.2?.6:0,f=Math.min(1,a.h/1.5);n=Math.max(n,(u*.85+d)*(.35+.65*f))}n=Math.min(1,n);let r=Gm.europa.nonIce;a=1+(r[0]-1)*n,o=1+(r[1]-1)*n,s=1+(r[2]-1)*n}n[r*3]=a,n[r*3+1]=o,n[r*3+2]=s}farRelief(e,t,n,r,i,a){let o=qm(this.moon?211:223),s=this.look,c=[],l=s.far+300,u=(e,t,o)=>e>n-o&&e<r+o&&t>i-o&&t<a+o;if(this.moon){let n=Math.PI*l*l,r=Math.round(.079*n*(12**-2-600**-2));for(let n=0;n<r;n++){let n=(12**-2-o()*(12**-2-600**-2))**-.5,r=o()*Math.PI*2,i=Math.sqrt(o())*l,a=e+Math.cos(r)*i,s=t+Math.sin(r)*i,d=o()<.03?.55+.45*o():.45*o()**2,f=.04+.16*d;u(a,s,n*1.1)||c.push({kind:`crater`,x:a,z:s,r:n/2,d:f*n,rim:f*n*(.1+.3*d)})}}else{let n=[.35,1.45,2.35];for(let r=0;r<120;r++){let i=n[r%3]+(o()-.5)*.25,a=o()*Math.PI*2,s=450+Math.sqrt(o())*(l-450),u=e+Math.cos(a)*s,d=t+Math.sin(a)*s,f=r<30,p=f?1500+o()*3e3:200+o()*900,m=f?300+o()*500:12+o()*40,h=f?15+o()*60:2+o()*7;c.push({kind:`ridge`,x:u,z:d,dx:Math.cos(i),dz:Math.sin(i),len:p,w:m,h,dbl:+(o()<.7)})}}let d=new Map;for(let e of c){let t,n,r,i;if(e.kind===`crater`){let a=e.r*2.2;t=e.x-a,n=e.x+a,r=e.z-a,i=e.z+a}else{let a=e.w*1.6,o=e.dx*e.len,s=e.dz*e.len;t=Math.min(e.x-o,e.x+o)-a,n=Math.max(e.x-o,e.x+o)+a,r=Math.min(e.z-s,e.z+s)-a,i=Math.max(e.z-s,e.z+s)+a}for(let a=Math.floor(t/200);a<=Math.floor(n/200);a++)for(let t=Math.floor(r/200);t<=Math.floor(i/200);t++){let n=a*8192+t,r=d.get(n);r||d.set(n,r=[]),r.push(e)}}return(e,t)=>{let n=d.get(Math.floor(e/200)*8192+Math.floor(t/200));if(!n)return 0;let r=0;for(let i of n)r+=Sp(i,e,t);return r}}groundMaterial(e=!1){let t=this.look,n=this.moon?new $o({vertexColors:!0}):new X({vertexColors:!0,roughness:.62,metalness:0}),r=t.albedo/.214;n.color.copy(Jm(r*t.tint[0],r*t.tint[1],r*t.tint[2]));let i=Xm(n,t,this.sunDir,null,`space-${this.world.id}-ground`);return n.userData.far=e,this.groundMats.push(n),{mat:n,hook:i}}async dress(e){let t=this.v,n=(e,n)=>t.tex(e,n),[r,i,a,o]=this.moon?await Promise.all([n(`${Vm}/moon/regolith_diff.jpg`,!0),n(`${Vm}/moon/regolith_nor.jpg`,!1),n(`${Vm}/moon/craterlets_nor.jpg`,!1),n(`${Vm}/moon/lrv_tyre.png`,!0)]):await Promise.all([n(`${Vm}/europa/frost_diff.jpg`,!0),n(`${Vm}/europa/frost_nor.jpg`,!1),n(`${Vm}/moon/craterlets_nor.jpg`,!1),Promise.resolve(null)]),s=this.moon?null:await n(`${Vm}/europa/lineae_mask.jpg`,!1);if(!(e!==t.dressGen||this.stale())){for(let e of this.groundMats){let t=e;t.map=r,t.normalMap=i,t.normalScale.set(this.moon?.55:.8,this.moon?.55:.8);let n=t.userData.phot;n.uCraterNor.value=a;let o=t.userData.far;if(n.uCraterK.value=this.moon?o?1/120:1/this.look.craterTile:o?0:1/6,s){n.uLineae.value=s,n.uLinK.value=1/240;let e=Gm.europa.nonIce;n.uNonIce.value.set(e[0],e[1],e[2])}t.needsUpdate=!0}o&&(o.repeat.set(3,1),this.tyre=o,this.mountCars()),this.groundDone=!0,t.groundReady=!0}}iceMaterial(){let e=Gm.europa.rockAlbedo/.57,t=$m();this.iceMat=new X({color:Jm(e*.96,e*.99,e*1.02),map:t.map,bumpMap:t.bumpMap,bumpScale:.14,roughnessMap:t.roughnessMap,roughness:.85,metalness:.04})}addRocks(){let e=this.v,t=this.world,n=[];e.stage.traverse(e=>{(e.name===`space-stone`||e.name===`space-pebble`)&&n.push(e)});for(let e of n)e.parent?.remove(e);let r=t.hazards.filter(e=>e.kind===`stone`),i=new jn;if(this.moon){if(!e.rockGeo||!e.rockMat)return;let n=e.rockMat.clone();n.color.copy(Jm(Gm.moon.rockAlbedo/.35,Gm.moon.rockAlbedo/.35*.97,Gm.moon.rockAlbedo/.35*.92)),n.envMapIntensity=0;let a=(r,a,o,s=!0)=>{let c=new Map;for(let e of r){let t=`${Math.floor(e.x/48)},${Math.floor(e.z/48)}`,n=c.get(t);n?n.push(e):c.set(t,[e])}for(let r of c.values()){let c=new Ii(o,n,r.length);r.forEach((e,n)=>{i.position.set(e.x,Q(t,e.x,e.z)-e.s*e.sink,e.z),i.rotation.set(0,e.ry,0),i.scale.set(e.s,e.s*e.flat,e.s),i.updateMatrix(),c.setMatrixAt(n,i.matrix)}),c.castShadow=s,c.receiveShadow=!0,c.name=a,c.instanceMatrix.needsUpdate=!0,c.computeBoundingSphere(),e.stage.add(c)}},o=new Io(.5,1);{let e=o.attributes.position;for(let t=0;t<e.count;t++){let n=e.getX(t),r=e.getY(t),i=e.getZ(t),a=1+.28*(Km(Math.round(n*997)+Math.round(r*463)*7+Math.round(i*211)*13)-.5);e.setXYZ(t,n*a,r*a,i*a)}o.computeVertexNormals()}a(r.map((e,t)=>({x:e.x,z:e.z,s:e.radius*2,ry:e.x*.7+t,flat:.62+Km(t)*.25,sink:.12})),`space-stone`,e.rockGeo);let s=qm(97),c=[],l=e=>e>=.8?27e-5*e**-3.68:27e-5*.8**-3.68*(e/.8)**-2.5,u=.03,d=.5,f=Math.round((l(u)-l(d))*t.length*44);for(let e=0;e<f;e++){let e=t.samples[Math.floor(s()*t.samples.length)],n=(s()*2-1)*22,r=e.x+e.lx*n+e.tx*(s()-.5)*2,i=e.z+e.lz*n+e.tz*(s()-.5)*2,a=u*(1-s()*(1-l(d)/l(u)))**(-1/2.5);a>.12&&mp(t,r,i).dist<t.halfWidth+.4||c.push({x:r,z:i,s:a,ry:s()*6,flat:.5+s()*.3,sink:.3})}a(c.filter(e=>e.s>=.09),`space-pebble`,o,!0),a(c.filter(e=>e.s<.09),`space-pebble`,o,!1)}else{let n=this.iceMat,a=Array.from({length:4},(e,t)=>eh(t)),o=Array.from({length:4},()=>[]);r.forEach((e,t)=>o[t%4].push({h:e,i:t}));let s=new W;for(let r=0;r<4;r++){let c=o[r];if(!c.length)continue;let l=new Ii(a[r],n,c.length);c.forEach(({h:e,i:n},r)=>{let a=e.radius*(.75+Km(n*3.1)*.85);i.position.set(e.x,Q(t,e.x,e.z)+a*.14,e.z),i.rotation.set((Km(n)-.5)*.45,Km(n*1.7)*6.28,(Km(n*2.3)-.5)*.45),i.scale.set(e.radius*(1.7+Km(n*4.1)*.5),a,e.radius*(1.4+Km(n*5.3)*.6)),i.updateMatrix(),l.setMatrixAt(r,i.matrix);let o=Km(n*9.7)*.35;s.setRGB(1-o*.08,1-o*.2,1-o*.34),l.setColorAt(r,s)}),l.castShadow=!0,l.receiveShadow=!0,l.name=`space-stone`,l.instanceMatrix.needsUpdate=!0,l.instanceColor&&(l.instanceColor.needsUpdate=!0),l.computeBoundingSphere(),e.stage.add(l)}}this.rocksDone=!0}mountCars(){let e=this.v;for(let t of Jf){let n=e.cars.get(t.id);n&&e.stage.remove(n.group);let r=this.moon?Zm(t.paint,this.tyre):rh(t.paint);e.stage.add(r.group),r.group.visible=!1,e.cars.set(t.id,r),e.spin.has(t.id)||e.spin.set(t.id,0)}}trimRover(e){e.updateMatrixWorld(!0);let t=new H().copy(e.matrixWorld).invert(),n=new V;e.traverse(e=>{let r=e;if(!r.isMesh)return;let i=r.geometry,a=ih.get(i);if(!a){let e=new H().multiplyMatrices(t,r.matrixWorld),o=i.attributes.position,s=i.index?Array.from(i.index.array):[...Array(o.count).keys()],c=[];for(let t=0;t<s.length;t+=3){let r=0,i=0;for(let a=0;a<3;a++)n.fromBufferAttribute(o,s[t+a]).applyMatrix4(e),r+=n.y/3,i+=n.z/3;r>1.3||i<-.85&&r>.62||c.push(s[t],s[t+1],s[t+2])}a=i.clone(),a.setIndex(c),ih.set(i,a)}r.geometry=a})}tick(e){if(!this.moon)return;let t=this.v,n=this.world.g;if(!this.dustMat){let e=Gm.moon,t=e.albedo*e.sunI*.9/Math.PI;this.dustMat=new ra({color:Jm(t*1.05,t,t*.9),size:.045,sizeAttenuation:!0,depthWrite:!1})}for(let r of e){let e=this.dust.get(r.id);if(!e){let n=new Lr;n.setAttribute(`position`,new G(new Float32Array(5040),3)),e=new ca(n,this.dustMat),e.frustumCulled=!1,e.name=`space-dust`,t.stage.add(e),this.dust.set(r.id,e)}let i=t.cars.get(r.id),a=Math.abs(r.v);if(e.visible=a>.4&&!!i?.group.visible,!e.visible)continue;let o=Cp(r.yaw),s=e.geometry.attributes.position.array,c=0;for(let[e,t]of[[-.915,-1.145],[.915,-1.145],[-.915,1.145],[.915,1.145]]){let i=r.x+o.fx*(-t-.3)+o.lx*-e,l=r.z+o.fz*(-t-.3)+o.lz*-e;for(let u=0;u<420;u++){let d=Km(u*1.37+e*3+t*7),f=Km(u*2.91+11+e),p=Km(u*4.13+23+t),m=a*(.12+.38*d*d),h=a*(.2+.6*f),g=a*(p-.5)*.35,_=2*m/n*Km(u*7.77+e*5+t*3),v=h*_-a*_,y=m*_-.5*n*_*_,b=i+o.fx*v+o.lx*g*_,x=l+o.fz*v+o.lz*g*_;s[c++]=b,s[c++]=r.h+.05+Math.max(0,y),s[c++]=x}}e.geometry.attributes.position.needsUpdate=!0}}},oh=6,sh=3,ch=35,lh=34,uh=[{a:-4,b:0,cell:.19,d0:24,d1:24},{a:0,b:3.5,cell:.19,d0:24,d1:22},{a:3.5,b:8,cell:.23,d0:20,d1:11},{a:8,b:15,cell:.36,d0:9,d1:3},{a:15,b:24,cell:.75,d0:2.5,d1:0}];function dh(e){let t=e>>>0;return()=>{t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function fh(e,t,n,r){let i=Math.imul(e,374761393)+Math.imul(t,668265263)+Math.imul(n,1274126177)+Math.imul(r,1442695041);return i=Math.imul(i^i>>>13,1274126177),i^=i>>>16,(i>>>0)/4294967296}function ph(e,t,n,r){let i=Math.floor(e),a=Math.floor(t),o=Math.floor(n),s=e-i,c=t-a,l=n-o,u=s*s*(3-2*s),d=c*c*(3-2*c),f=l*l*(3-2*l),p=0;for(let e=0;e<2;e++)for(let t=0;t<2;t++)for(let n=0;n<2;n++){let s=(n?u:1-u)*(t?d:1-d)*(e?f:1-f);p+=s*fh(i+n,a+t,o+e,r)}return p*2-1}function mh(e,t,n,r){return .62*ph(e,t,n,r)+.27*ph(e*2.1+5.2,t*2.1+1.3,n*2.1+7.7,r+11)+.11*ph(e*4.3+9.1,t*4.3+3.7,n*4.3+2.9,r+23)}function hh(e,t){let n=ph(e*.21,.37,t*.21,5),r=ph(e*.62+3.1,1.9,t*.62+8.4,9),i=ph(e*1.7+1.3,4.2,t*1.7+2.2,13);return Nt.clamp(.5+.42*n+.22*r+.08*i,0,1)}var gh=[{kind:`round`,dims:[1,.76,.86],rough:.08},{kind:`lumpy`,dims:[1,.68,.8],rough:.15},{kind:`broken`,dims:[1,.7,.84],rough:.1},{kind:`round`,dims:[.86,.78,1],rough:.1},{kind:`chip`,dims:[1,.62,.9],rough:.11},{kind:`broken`,dims:[.92,.66,1],rough:.12}];function _h(e){return gh[e%oh].dims[1]}function vh(e,t){let n=gh[e%oh],r=[2,1,0][t],i=new Io(1,r),a=i.index?i.toNonIndexed():i,o=a.attributes.position,s=17+e*31,c=dh(101+e*7),l=[],u=n.kind===`broken`?3:+(n.kind===`chip`);for(let e=0;e<u;e++){let e=c()*Math.PI*2,t=(c()-.3)*.9,r=new V(Math.cos(e),t,Math.sin(e)).normalize();l.push({n:r,d:(n.kind===`chip`?.62:.66)+c()*.14})}let d=new V,f=new Float32Array(o.count);for(let e=0;e<o.count;e++){d.fromBufferAttribute(o,e).normalize();let t=d.x,r=d.y,i=d.z,a=1+.16*mh(t*1.1+2,r*1.1,i*1.1+4,s);a+=n.rough*mh(t*3.2,r*3.2+3,i*3.2,s+5),a+=.025*ph(t*7.5,r*7.5,i*7.5,s+9);let c=t*a*n.dims[0]*.5,u=r*a*n.dims[1]*.5,p=i*a*n.dims[2]*.5,m=0;for(let e of l){let t=new V(c/(n.dims[0]*.5),u/(n.dims[1]*.5),p/(n.dims[2]*.5)),r=t.dot(e.n);r>e.d&&(t.addScaledVector(e.n,e.d-r),c=t.x*n.dims[0]*.5,u=t.y*n.dims[1]*.5,p=t.z*n.dims[2]*.5,m=1)}f[e]=m,u<-.22*n.dims[1]*.5&&(u=-.22*n.dims[1]*.5+(u+.22*n.dims[1]*.5)*.45),o.setXYZ(e,c,u,p)}a.computeVertexNormals();let p=new Float32Array(o.count*2);a.attributes.normal;for(let t=0;t<o.count;t++){let n=o.getX(t),r=o.getY(t),i=o.getZ(t),a=Math.atan2(i,n)/(Math.PI*2)+.5+e*.17,s=Math.hypot(n,r,i)||1;p[t*2]=a*1.6,p[t*2+1]=(Math.asin(Nt.clamp(r/s,-1,1))/Math.PI+.5)*1.6+e*.11}a.setAttribute(`uv`,new G(p,2)),a.computeBoundingBox();let m=a.boundingBox,h=new Float32Array(o.count*3);for(let e=0;e<o.count;e++){let t=(o.getY(e)-m.min.y)/Math.max(1e-6,m.max.y-m.min.y),n=.74+.26*Nt.smoothstep(t,0,.55);f[e]&&(n*=.97),h[e*3]=h[e*3+1]=h[e*3+2]=n}return a.setAttribute(`color`,new G(h,3)),a.computeBoundingSphere(),a}var yh=class{v;w;material;ground;group=new U;meshes=[];counts=new Int32Array(18);tris=new Float64Array(sh);contact;contactCount=0;tiles=new Map;tileBounds=[];hazards=new Map;step=4;frustum=new Bi;matrix=new H;camPos=new V;lastProj=new H;lastView=new H;valid=!1;previousHook;hook;constructor(e,t,n,r){this.v=e,this.w=t,this.material=n,this.ground=r,this.group.name=`titan-cobble-field`,e.stage.add(this.group);for(let e=0;e<t.samples.length;e+=this.step){let n=t.samples[e],r=t.samples[(e+this.step)%t.samples.length],i=new V((n.x+r.x)/2,n.roadH,(n.z+r.z)/2);this.tileBounds.push(new kr(i,t.halfWidth+24+16))}for(let e of t.hazards){let t=Math.floor(e.x/8)+`,`+Math.floor(e.z/8),n=this.hazards.get(t);n||this.hazards.set(t,n=[]),n.push(e)}for(let e=0;e<sh;e++)for(let t=0;t<oh;t++){let r=this.makeMesh(vh(t,e),n,[512,1024,1024][e],`titan-cobble-lod`+e);this.tris[e]=(r.geometry.index?r.geometry.index.count:r.geometry.attributes.position.count)/3,r.receiveShadow=!0,this.meshes.push(r)}let i=new Lr;i.setAttribute(`position`,new K([-.5,0,-.5,-.5,0,.5,.5,0,-.5,.5,0,.5],3)),i.setIndex([0,1,2,2,1,3]),i.computeBoundingSphere();let a=new $r({color:3810836,transparent:!0,opacity:.34,depthWrite:!1,fog:!1,polygonOffset:!0,polygonOffsetFactor:-1,polygonOffsetUnits:-4});a.onBeforeCompile=e=>{e.vertexShader=`varying vec2 vContact;
varying float vContactDist;
`+e.vertexShader,e.vertexShader=e.vertexShader.replace(`#include <begin_vertex>`,`#include <begin_vertex>
vContact = position.xz * 2.0;`),e.vertexShader=e.vertexShader.replace(`#include <project_vertex>`,`#include <project_vertex>
vContactDist = length(mvPosition.xyz);`),e.fragmentShader=`varying vec2 vContact;
varying float vContactDist;
`+e.fragmentShader,e.fragmentShader=e.fragmentShader.replace(`#include <alphamap_fragment>`,`#include <alphamap_fragment>
diffuseColor.a *= (1.0 - smoothstep(0.18, 1.0, length(vContact))) * (1.0 - smoothstep(8.0, 18.0, vContactDist));`)},a.customProgramCacheKey=()=>`titan-contact-ao-v3`,this.contact=this.makeMesh(i,a,4096,`titan-contact`),this.contact.renderOrder=1,this.previousHook=e.scene.onBeforeRender,this.hook=(...t)=>{this.previousHook.apply(e.scene,t),this.update(t[2])},e.scene.onBeforeRender=this.hook}makeMesh(e,t,n,r){let i=new Ii(e,t,n);return i.name=r,i.count=0,i.frustumCulled=!1,i.castShadow=!1,i.instanceMatrix.setUsage(Je),r!==`titan-contact`&&(i.setColorAt(0,new W(1,1,1)),i.instanceColor.setUsage(Je)),this.group.add(i),i}grow(e,t){if(t<=e.instanceMatrix.count)return e;let n=e.instanceMatrix.count;for(;n<t;)n*=2;let r=this.makeMesh(e.geometry,e.material,n,e.name);return r.instanceMatrix.array.set(e.instanceMatrix.array),e.instanceColor&&r.instanceColor&&r.instanceColor.array.set(e.instanceColor.array),r.receiveShadow=e.receiveShadow,r.renderOrder=e.renderOrder,this.group.remove(e),e.dispose(),r}makeTile(e){let t=this.w,n=t.samples,r=e*this.step,i=Math.min(n.length,r+this.step),a=dh(29091+e*7919),o=Array.from({length:oh},()=>[]),s=new jn,c=new V,l=new V,u=new Pt,d=new Pt,f=new Pt,p=new V,m=new V(0,1,0),h=new Pt,g=new mn,_=0;for(let e=r;e<i;e++){let r=n[e],i=n[(e+1)%n.length],v=Math.hypot(i.x-r.x,i.z-r.z);for(let e of[-1,1])for(let n of uh){let y=Math.max(1,Math.round(v/n.cell)),b=Math.max(1,Math.round((n.b-n.a)/n.cell)),x=v/y,S=(n.b-n.a)/b;for(let v=0;v<y;v++)for(let C=0;C<b;C++){let b=(v+.15+a()*.7)/y,w=n.a+(C+.15+a()*.7)*S,T=r.lx+(i.lx-r.lx)*b,E=r.lz+(i.lz-r.lz)*b,D=e*(t.halfWidth+w),O=r.x+(i.x-r.x)*b+T*D,k=r.z+(i.z-r.z)*b+E*D,A=hh(O,k),ee=Nt.smoothstep(A,.47,.6),te=ee,ne=Nt.lerp(n.d0,n.d1,(w-n.a)/(n.b-n.a)),j=Math.min(.97,ne*(.1+1.55*ee)*x*S);if(a()>j)continue;let re=a(),M;M=re<.42-.12*te?.05+a()*.035:re<.84-.06*te?.085+a()*.055:.14+a()*.07;let ie=Nt.smoothstep(w,3,20);M=.05+(M-.05)*(1-.48*ie);let ae=mp(t,O,k);if(ae.dist>t.halfWidth+25)continue;let oe=!1,se=Math.floor(O/8),ce=Math.floor(k/8);for(let e=-1;e<=1&&!oe;e++)for(let t=-1;t<=1&&!oe;t++){let n=this.hazards.get(se+e+`,`+(ce+t));if(n){for(let e of n)if(Math.hypot(O-e.x,k-e.z)<e.radius+M*.5){oe=!0;break}}}if(oe)continue;let le=Math.min(5,Math.floor(a()*oh)),ue=.86+a()*.28,N=.82+a()*.34,de=.82+a()*.36,fe=(a()-.5)*.36,pe=(a()-.5)*.36,me=this.ground(O,k,ae.dist),he=.12,ge=(this.ground(O+he,k,ae.dist)-me)/he,_e=(this.ground(O,k+he,ae.dist)-me)/he;p.set(-ge,1,-_e).normalize(),f.setFromUnitVectors(m,p);let ve=a()*Math.PI*2;d.setFromAxisAngle(m,ve),u.copy(f).multiply(d),h.setFromEuler(g.set(fe,0,pe)),u.multiply(h);let ye=_h(le),be=M*ue,xe=M*ue*de,Se=M*ue*N,Ce=M*ue*ye*N,we=.18+a()*.3;c.set(O,me,k).addScaledVector(p,Ce*(.5-we)),l.set(be,Se,xe),s.matrix.compose(c,u,l);let Te=o[le];for(let e=0;e<16;e++)Te.push(s.matrix.elements[e]);c.set(O,me,k).addScaledVector(p,.009),l.set(be*1.7*1,1,xe*1.7*1),s.matrix.compose(c,u,l);for(let e=0;e<16;e++)Te.push(s.matrix.elements[e]);Te.push(.86+a()*.18,M*ue,a()),_++}}}let v=this.tileBounds[e];return{center:v.center,radius:v.radius,sides:[],parts:o.map(e=>new Float32Array(e)),count:_}}visible(e,t,n,r){let i=this.frustum.planes;for(let a=0;a<6;a++){let o=i[a];if(o.normal.x*e+o.normal.y*t+o.normal.z*n+o.constant<-r)return!1}return!0}update(e){let t=e;if(this.valid&&this.lastProj.equals(t.projectionMatrix)&&this.lastView.equals(t.matrixWorldInverse))return;this.lastProj.copy(t.projectionMatrix),this.lastView.copy(t.matrixWorldInverse),this.valid=!0,t.getWorldPosition(this.camPos);let n=this.camPos;this.matrix.multiplyMatrices(t.projectionMatrix,t.matrixWorldInverse),this.frustum.setFromProjectionMatrix(this.matrix,t.coordinateSystem,t.reversedDepth),this.counts.fill(0),this.contactCount=0;for(let e=0;e<this.tileBounds.length;e++){let t=this.tileBounds[e];if(t.center.distanceTo(n)>lh+t.radius||!this.visible(t.center.x,t.center.y,t.center.z,t.radius+8))continue;let r=this.tiles.get(e);r?(this.tiles.delete(e),this.tiles.set(e,r)):(r=this.makeTile(e),this.tiles.set(e,r),this.tiles.size>40&&this.tiles.delete(this.tiles.keys().next().value));for(let e=0;e<oh;e++){let t=r.parts[e];for(let r=0;r<t.length;r+=ch){let i=t[r+12],a=t[r+13],o=t[r+14],s=i-n.x,c=a-n.y,l=o-n.z,u=s*s+c*c+l*l;if(u>1156)continue;let d=t[r+33],f=t[r+34],p=Math.sqrt(u),m=.62*f+.38*((d-.05)/.15),h=Math.min(lh,9+25*Nt.clamp(m,0,1)**.8);if(p>=h||!this.visible(i,a,o,d))continue;let g=(p<2.5+27*d?0:p<6+48*d?1:2)*oh+e,_=this.counts[g]++,v=this.meshes[g];_>=v.instanceMatrix.count&&(v=this.meshes[g]=this.grow(v,_+1));let y=v.instanceMatrix.array,b=_*16,x=1-Nt.smoothstep(p,h*.78,h);for(let e=0;e<16;e++)y[b+e]=t[r+e];if(x<1){for(let e=0;e<12;e++)e%4!=3&&(y[b+e]*=x);y[b+13]=t[r+29]+(a-t[r+29])*x}let S=v.instanceColor.array,C=t[r+32];if(S[_*3]=C,S[_*3+1]=C*.985,S[_*3+2]=C*.955,p<24){let e=this.contactCount++;e>=this.contact.instanceMatrix.count&&(this.contact=this.grow(this.contact,e+1));let n=this.contact.instanceMatrix.array;for(let i=0;i<16;i++)n[e*16+i]=t[r+16+i]}}}}for(let e=0;e<this.meshes.length;e++)this.upload(this.meshes[e],this.counts[e]);this.upload(this.contact,this.contactCount)}upload(e,t){if(e.count=t,e.visible=t>0,!t)return;let n=e.instanceMatrix;if(n.clearUpdateRanges(),n.addUpdateRange(0,t*16),n.needsUpdate=!0,e.instanceColor){let n=e.instanceColor;n.clearUpdateRanges(),n.addUpdateRange(0,t*3),n.needsUpdate=!0}}dispose(){this.v.scene.onBeforeRender===this.hook&&(this.v.scene.onBeforeRender=this.previousHook),this.tiles.clear(),this.group.traverse(e=>{e.isInstancedMesh&&e.dispose()})}},bh=`/assets/atmo`;function xh(e){return e.id===`titan`||e.id===`venus`}var Sh={titan:{radius:2574700,exposure:1.06,fogColor:12424034,fogDensity:.0112,skyHorizonHex:12424034,skyZenithHex:14069884,skyGlowHex:14859916,hemiSky:14992014,hemiGround:5720119,hemiIntensity:2.35,sunColor:15454370,sunIntensity:.3,castShadow:!0,groundTile:16,groundTint:16777215,trackDarken:1,rockTint:16777215},venus:{radius:6051800,exposure:1,fogColor:12094275,fogDensity:.0255,skyHorizonHex:12094275,skyZenithHex:13212496,skyGlowHex:13871196,hemiSky:16773343,hemiGround:16773343,hemiIntensity:2,sunColor:16773343,sunIntensity:.16,castShadow:!1,groundTile:14,groundTint:16251887,trackDarken:.94,rockTint:14276812}};function Ch(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function wh(e){let t=Math.sin(e*127.1+311.7)*43758.5453;return t-Math.floor(t)}function Th(e){let t=new U,n=[],r=[],i=[],a=new X({color:13146948,metalness:.28,roughness:.38}),o=new X({color:12105132,metalness:.26,roughness:.42}),s=new X({color:3882822,metalness:.25,roughness:.55}),c=new X({color:10133672,metalness:.3,roughness:.4}),l=new X({color:e,metalness:.16,roughness:.48}),u=new X({color:2763048,metalness:.05,roughness:.88}),d=new X({color:4012856,metalness:.08,roughness:.82}),f=new X({color:6449266,metalness:.26,roughness:.46}),p=new X({color:4933701,metalness:.26,roughness:.56}),m=new X({color:14473422,metalness:.12,roughness:.44,side:2}),h=new X({color:5575700,emissive:3147784,emissiveIntensity:.3,roughness:.4});i.push(h);let g=.52,_=1.3,v=new q(new J(1.16,.52,2.05),a);v.position.set(0,.9,.05),v.castShadow=!0,v.receiveShadow=!0,t.add(v);for(let e of[.64,1.16]){let n=new q(new J(1.24,.06,2.14),s);n.position.set(0,e,.05),t.add(n)}for(let e of[-.6,.6]){for(let n of[-.96,-.32,.32,.96]){let r=new q(new J(.05,.54,.05),s);r.position.set(e,.9,n+.05),t.add(r)}let n=new q(new J(.04,.38,1.75),o);n.position.set(e*.99,.89,.05),t.add(n);for(let n=0;n<5;n++){let r=new q(new J(.05,.03,.42),s);r.position.set(e*1.02,.78+n*.06,.35),t.add(r)}let r=new q(new J(.05,.08,1.88),l);r.position.set(e*1.01,1.09,.05),t.add(r)}let y=new q(new J(1.06,.32,.56),a);y.position.set(0,.8,-1.16),y.rotation.x=.28,y.castShadow=!0,t.add(y);let b=new q(new J(.96,.05,.65),c);b.position.set(0,.56,-1.12),b.rotation.x=-.35,t.add(b);let x=new q(new J(1.12,.06,1.98),o);x.position.set(0,1.21,.06),x.castShadow=!0,t.add(x);let S=new q(new J(.46,.1,.34),s);S.position.set(0,1.27,-.58),t.add(S);let C=new q(new J(1.38,.05,.06),c);C.position.set(0,1.26,.05),t.add(C);for(let e of[-1,1]){let n=e*.66,r=new q(new Y(.08,.08,.12,12),s);r.rotation.z=Math.PI/2,r.position.set(n,.78,0),t.add(r);let i=new q(new Y(.038,.042,1.38,10),c);i.position.set(e*.76,.68,-.64),i.rotation.x=Math.PI/2+.16,i.rotation.z=-e*.14,t.add(i);let a=new q(new Y(.038,.042,1.38,10),c);a.position.set(e*.76,.68,.64),a.rotation.x=Math.PI/2-.16,a.rotation.z=-e*.14,t.add(a);for(let n of[-1.3,_]){let r=new q(new Y(.045,.05,.34,10),s);r.position.set(e*.84,.66,n),t.add(r);let i=new q(new Y(.09,.09,.24,12),s);i.rotation.z=Math.PI/2,i.position.set(e*.82,g,n),t.add(i)}}let w=new U;w.position.set(0,1,1.36),w.rotation.x=-.34;let T=new q(new Y(.16,.18,.88,16),p);T.rotation.x=Math.PI/2,T.castShadow=!0,w.add(T);let E=new q(new Y(.17,.17,.08,16),c);E.rotation.x=Math.PI/2,E.position.set(0,0,.45),w.add(E);for(let e=0;e<8;e++){let t=e/8*Math.PI*2,n=new q(new J(.022,.15,.78),s);n.position.set(Math.cos(t)*.21,Math.sin(t)*.21,0),n.rotation.z=t,w.add(n)}t.add(w);for(let e of[-.26,.26]){let n=new q(new Y(.022,.022,.52,8),c);n.position.set(e,.82,1.18),n.rotation.x=.72,t.add(n)}let D=new q(new Y(.05,.06,.48,10),c);D.position.set(-.3,1.46,.56),t.add(D);let O=new q(new Bo(.44,22,12,0,Math.PI*2,0,.92),m);O.position.set(-.3,1.78,.56),O.rotation.x=Math.PI+.52,O.rotation.z=.2,O.castShadow=!0;let k=new q(new Y(.035,.05,.1,10),s);k.position.set(0,.34,0),O.add(k);let A=new q(new Y(.018,.022,.34,8),s);A.position.set(0,.17,0),O.add(A),t.add(O);let ee=new q(new Y(.032,.038,.88,10),c);ee.position.set(.36,1.65,.48),t.add(ee);let te=new q(new J(.34,.12,.14),o);te.position.set(.36,2.1,.46),te.castShadow=!0,t.add(te);for(let e of[-.1,.1]){let n=new q(new Y(.032,.032,.05,10),s);n.rotation.x=Math.PI/2,n.position.set(.36+e,2.1,.38),t.add(n)}let ne=new q(new Y(.014,.018,.72,8),s);ne.position.set(.52,1.56,.86),ne.rotation.z=-.18,t.add(ne);let j=new q(new J(.56,.09,.1),s);j.position.set(0,1.08,-1.24),t.add(j);let re=new X({color:16770744,emissive:16762472,emissiveIntensity:1.3,roughness:.2});for(let e of[-.36,.36]){let n=new q(new Y(.048,.048,.05,10),re);n.rotation.x=Math.PI/2,n.position.set(e,.88,-1.44),t.add(n)}for(let e of[-.42,.42]){let n=new q(new J(.16,.07,.05),h);n.position.set(e,.96,1.09),t.add(n)}let M=new Y(g*.97,g*.97,.36,24);M.rotateZ(Math.PI/2);let ie=new Y(g*.86,g*.97,.06,24);ie.rotateZ(Math.PI/2);let ae=new Y(g*.44,g*.44,.38,16);ae.rotateZ(Math.PI/2);let oe=new Y(g*.2,g*.24,.43,12);oe.rotateZ(Math.PI/2);let se=new J(.2,.05,.065);for(let[e,i,a]of[[-1,-1.3,!0],[1,-1.3,!0],[-1,_,!1],[1,_,!1]]){let o=new U;o.position.set(e,g,i);let s=new U,l=new q(M,u);l.castShadow=!0,l.receiveShadow=!0,s.add(l);let p=new q(ie,u);p.position.set(.2,0,0),s.add(p);let m=new q(ie,u);m.position.set(-.2,0,0),m.rotation.z=Math.PI,s.add(m);let h=new q(ae,f);s.add(h);let _=new q(oe,c);s.add(_);for(let e=0;e<14;e++){let t=e/14*Math.PI*2,n=e%2==0?1:-1,r=new q(se,d);r.position.set(n*.085,Math.sin(t)*.514,Math.cos(t)*.514),r.rotation.x=-t,r.rotation.y=n*.28,s.add(r)}o.add(s),t.add(o),n.push(s),a&&r.push(o)}return{group:t,wheels:n,steered:r,lampMat:h,brakeMats:i,spinPerMetre:-1/g}}function Eh(e){let t=new U,n=[],r=[],i=[],a=new X({color:10788500,metalness:.34,roughness:.42}),o=new X({color:7762539,metalness:.32,roughness:.48}),s=new X({color:4538942,metalness:.3,roughness:.52}),c=new X({color:11960910,metalness:.34,roughness:.38}),l=new X({color:e,metalness:.18,roughness:.48}),u=new X({color:6297616,emissive:3673096,emissiveIntensity:.3,roughness:.4});i.push(u);let d=.44,f=.9,p=1.2,m=new q(new J(1.18,.28,2.2),s);m.position.set(0,.58,.02),m.castShadow=!0,m.receiveShadow=!0,t.add(m);let h=new q(new J(.98,.3,1.92),a);h.position.set(0,.85,.04),h.castShadow=!0,t.add(h);for(let e of[-1,1]){let n=new q(new J(.18,.32,1.96),o);n.position.set(e*.55,.82,.04),n.rotation.z=e*.42,t.add(n);for(let n=0;n<7;n++){let r=new q(new J(.08,.16,.03),c);r.position.set(e*.63,.66,-.55+n*.18),t.add(r)}let r=new q(new J(.05,.06,1.48),l);r.position.set(e*.59,.86,.04),t.add(r)}let g=new q(new J(.96,.24,.52),a);g.position.set(0,.72,-1.06),g.rotation.x=.48,t.add(g);for(let e of[-.42,.06]){let n=new q(new Y(.24,.26,.09,16),c);n.position.set(0,1.03,e),t.add(n);let r=new q(new Bo(.22,16,8,0,Math.PI*2,0,Math.PI*.45),a);r.position.set(0,1.05,e),t.add(r)}for(let e of[-1,1]){let n=new q(new Y(.07,.07,.12,12),c);n.rotation.z=Math.PI/2,n.position.set(e*.62,.62,0),t.add(n);for(let n of[-1,1]){let r=new q(new J(.06,.07,1.25),o);r.position.set(e*.7,.54,n*.6),r.rotation.x=-n*.14,r.rotation.y=e*n*.1,t.add(r)}}for(let e of[-1.2,p]){let n=new q(new Y(.045,.045,f*1.78,10),s);n.rotation.z=Math.PI/2,n.position.set(0,d,e),t.add(n)}let _=new q(new Y(.032,.032,1.48,12),a);_.rotation.z=Math.PI/2,_.position.set(0,.48,-1.52),t.add(_);for(let e of[-.46,.46]){let n=new q(new J(.05,.06,.56),s);n.position.set(e,.53,-1.26),n.rotation.x=.16,t.add(n);let r=new q(new Y(.045,.045,.16,10),c);r.rotation.x=Math.PI/2,r.position.set(e,.56,-1.1),t.add(r)}let v=new q(new Y(.28,.34,.2,14),s);v.position.set(0,1.08,.62),t.add(v);let y=new q(new Vo(.42,.026,8,20),a);y.rotation.x=Math.PI/2,y.position.set(0,1.2,.62),t.add(y);let b=new q(new Vo(.36,.024,8,20),a);b.rotation.x=Math.PI/2,b.position.set(0,1.98,.62),t.add(b);let x=new q(new Y(.07,.08,.07,12),c);x.position.set(0,1.98,.62),t.add(x);for(let e=0;e<4;e++){let n=e/4*Math.PI*2+Math.PI/4,r=new q(new Y(.018,.022,.8,8),o);r.position.set(Math.cos(n)*.39,1.59,.62+Math.sin(n)*.39),r.rotation.z=Math.cos(n)*.075,r.rotation.x=-Math.sin(n)*.075,t.add(r);let i=new q(new J(.36,.022,.026),o);i.position.set(Math.cos(n)*.18,1.98,.62+Math.sin(n)*.18),i.rotation.y=-n,t.add(i)}let S=new U;S.position.set(0,1.59,.62);let C=new q(new Y(.032,.032,.78,12),a);S.add(C);for(let e of[-.34,0,.34]){let t=new q(new Y(.3,.3,.02,16),o);t.position.set(0,e,0),S.add(t)}let w=new Y(.18,.18,.66,16,1,!0,0,Math.PI),T=new X({color:12761776,metalness:.36,roughness:.34,side:2}),E=new q(w,T);E.position.set(.12,0,0),S.add(E);let D=new q(w,T);D.position.set(-.12,0,0),D.rotation.y=Math.PI,S.add(D),t.add(S);let O=new q(new Y(.022,.026,.62,8),a);O.position.set(-.44,1.3,.98),t.add(O);let k=new q(new Ro(.13,0),c);k.position.set(-.44,1.66,.98),t.add(k);for(let e of[-.38,.38]){let n=new q(new J(.14,.06,.05),u);n.position.set(e,.68,1.13),t.add(n)}let A=new Y(d,d,.3,22,1,!0);A.rotateZ(Math.PI/2);let ee=new Vo(d*.98,.022,8,22);ee.rotateY(Math.PI/2);let te=new Y(d*.3,d*.32,.34,14);te.rotateZ(Math.PI/2);let ne=new J(.06,d*1.9,.04),j=new J(.32,.042,.05),re=new X({color:7762282,metalness:.34,roughness:.44,side:2});for(let[e,i,o]of[[-.9,-1.2,!0],[f,-1.2,!0],[-.9,p,!1],[f,p,!1]]){let l=new U;l.position.set(e,d,i);let u=new U,f=new q(A,re);f.castShadow=!0,u.add(f);for(let e of[-.14,.14]){let t=new q(ee,a);t.position.set(e,0,0),u.add(t)}let p=new q(te,c);u.add(p);for(let e=0;e<6;e++){let t=new q(ne,s);t.rotation.x=e/6*Math.PI,u.add(t)}for(let e=0;e<14;e++){let t=e/14*Math.PI*2,n=new q(j,s);n.position.set(0,Math.sin(t)*d,Math.cos(t)*d),n.rotation.x=-t,n.rotation.y=(e%2==0?1:-1)*.16,u.add(n)}l.add(u),t.add(l),n.push(u),o&&r.push(l)}return{group:t,wheels:n,steered:r,lampMat:u,brakeMats:i,spinPerMetre:-1/d,turbine:S}}function Dh(e){return vh(e+2,0)}function Oh(e){let t=6+e%3,n=new Y(.5,.58,.44,t,3),r=n.attributes.position,i=e*23.7+5.1,a=(wh(e*3.1)-.5)*.18,o=(wh(e*5.7)-.5)*.18;for(let n=0;n<r.count;n++){let s=r.getX(n),c=r.getY(n),l=r.getZ(n),u=.8+.38*wh(Math.floor((Math.atan2(l,s)+Math.PI)/(2*Math.PI)*t)+i),d=c>.04?.9:c<-.06?1.08:1.02;if(s*=u*d*(1.05+.25*wh(e+11)),l*=u*d*(.76+.36*wh(e+17)),c>.12){let e=Math.hypot(s,l);c+=a*s+o*l+Math.max(0,e-.32)*.14}r.setXYZ(n,s,c,l)}return n.computeVertexNormals(),n}var kh=class{v;world;look;titan;sunDir;gone=!1;groundDone=!1;rocksDone=!1;groundMat=null;rockMat=null;turbines=[];cobbles=null;constructor(e,t){this.v=e,this.world=t,this.titan=t.id===`titan`,this.look=this.titan?Sh.titan:Sh.venus,this.sunDir=new V(t.sun[0],t.sun[1],t.sun[2]).normalize()}dispose(){this.gone=!0,this.cobbles?.dispose(),this.cobbles=null;let e=this.v.sun.shadow;e.camera.left=-55,e.camera.right=55,e.camera.top=55,e.camera.bottom=-55,e.camera.updateProjectionMatrix()}stale(){return this.gone||this.v.world!==this.world}ready(){return this.groundDone&&this.rocksDone}build(){let e=this.v,t=this.look;e.scene.background=new W(t.fogColor),e.scene.fog=new zn(t.fogColor,t.fogDensity),e.scene.environment=null,e.scene.environmentIntensity=0,e.renderer.toneMappingExposure=t.exposure,e.sun.color.setHex(t.sunColor),e.sun.intensity=t.sunIntensity,e.sunDir.copy(this.sunDir),e.hemi.color.setHex(t.hemiSky),e.hemi.groundColor.setHex(t.hemiGround),e.hemi.intensity=t.hemiIntensity,e.eyeShadows=t.castShadow,e.eyeRenderer&&(e.eyeRenderer.shadowMap.enabled=t.castShadow);let n=e.sun.shadow;n.radius=7,n.camera.left=-36,n.camera.right=36,n.camera.top=36,n.camera.bottom=-36,n.camera.updateProjectionMatrix(),n.bias=-4e-4,n.normalBias=.06;for(let t of[e.camera,e.eyeCam])t.far=1400,t.updateProjectionMatrix();this.buildSky(),this.buildGround()}buildSky(){let e=this.v,t=this.look,n=new U;n.name=`atmo-sky`;let r=new Xo({side:1,depthWrite:!1,depthTest:!1,fog:!1,uniforms:{uHorizon:{value:new W(t.skyHorizonHex)},uZenith:{value:new W(t.skyZenithHex)},uGlow:{value:new W(t.skyGlowHex)},uSun:{value:this.sunDir.clone()},uGlowPow:{value:this.titan?2.2:1.4},uGlowAmt:{value:this.titan?.16:.1}},vertexShader:`
        varying vec3 vDir;
        void main() {
          vDir = normalize(position);
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,fragmentShader:`
        uniform vec3 uHorizon;
        uniform vec3 uZenith;
        uniform vec3 uGlow;
        uniform vec3 uSun;
        uniform float uGlowPow;
        uniform float uGlowAmt;
        varying vec3 vDir;
        void main() {
          vec3 d = normalize(vDir);
          float h = clamp(d.y, 0.0, 1.0);
          float t = pow(h, 0.58);
          vec3 col = mix(uHorizon, uZenith, t);
          // Broad diffuse zenith/forward scattering (zero visible solar disc)
          float s = max(dot(d, normalize(uSun)), 0.0);
          col = mix(col, uGlow, pow(s, uGlowPow) * uGlowAmt * smoothstep(0.03, 0.35, h));
          gl_FragColor = vec4(col, 1.0);
          #include <tonemapping_fragment>
          #include <colorspace_fragment>
        }
      `}),i=new q(new Bo(560,32,20),r);i.renderOrder=-1,i.frustumCulled=!1,n.add(i),e.dome=n,e.scene.add(n)}visualHeight(e,t,n){let r=this.world,i=Q(r,e,t);if(n<=34)return i;let a=Nt.smoothstep(n,34,145);if(this.titan){let n=e*.31-t*.95,r=e*.95+t*.31,o=(.5+.5*Math.sin(n*.068+Math.sin(r*.008)*1.4))**1.65*11.5-1.5;return Nt.lerp(i,o,a)}{let n=Math.sin((e*.85+t*.52)*.035)*.75+Math.cos((e*.42-t*.91)*.022)*.55;return Nt.lerp(i,n,a)}}buildGround(){let e=this.world,t=this.look,n=new X({color:t.groundTint,roughness:this.titan?.94:.9,metalness:.03,vertexColors:!0});this.groundMat=n;let r=e.samples,i=r.length,a=e.halfWidth+e.shoulder+12,o=new Float32Array((i+1)*23*3),s=new Float32Array((i+1)*23*3),c=new Float32Array((i+1)*23*2),l=[];for(let n=0;n<=i;n++){let l=r[n%i];for(let r=0;r<=22;r++){let i=(r/22*2-1)*a,u=l.x+l.lx*i,d=l.z+l.lz*i,f=Q(e,u,d),p=n*23+r;o[p*3]=u,o[p*3+1]=f,o[p*3+2]=d,c[p*2]=u/t.groundTile,c[p*2+1]=d/t.groundTile;let m=1-Nt.smoothstep(Math.abs(i),e.halfWidth*.72,e.halfWidth+1.5),h=Nt.lerp(1,t.trackDarken,m);s[p*3]=h,s[p*3+1]=h,s[p*3+2]=h}}for(let e=0;e<i;e++)for(let t=0;t<22;t++){let n=e*23+t,r=(e+1)*23+t;l.push(n,r,n+1,n+1,r,r+1)}let u=new Lr;u.setAttribute(`position`,new G(o,3)),u.setAttribute(`color`,new G(s,3)),u.setAttribute(`uv`,new G(c,2)),u.setIndex(l),u.computeVertexNormals();let d=new q(u,n);d.receiveShadow=!0,d.name=`atmo-ribbon`,this.v.stage.add(d);let f=1/0,p=-1/0,m=1/0,h=-1/0;for(let e of r)f=Math.min(f,e.x),p=Math.max(p,e.x),m=Math.min(m,e.z),h=Math.max(h,e.z);let g=(f+p)*.5,_=(m+h)*.5;f-=420,p+=420,m-=420,h+=420;let v=new Float32Array(77763),y=new Float32Array(77763),b=new Float32Array(51842),x=[];for(let n=0;n<=160;n++){let r=m+n/160*(h-m);for(let i=0;i<=160;i++){let o=f+i/160*(p-f),s=n*161+i,c=mp(e,o,r).dist,l=c<a-2?.08:0,u=Math.hypot(o-g,r-_),d=u*u/(2*t.radius),m=this.visualHeight(o,r,c)-l-d;v[s*3]=o,v[s*3+1]=m,v[s*3+2]=r,b[s*2]=o/t.groundTile,b[s*2+1]=r/t.groundTile;let h=this.titan?Nt.clamp(.96-m*.012,.78,1.06):Nt.clamp(.95+m*.015,.85,1.05);y[s*3]=h,y[s*3+1]=h,y[s*3+2]=h}}for(let e=0;e<160;e++)for(let t=0;t<160;t++){let n=e*161+t,r=n+161;x.push(n,r,n+1,n+1,r,r+1)}let S=new Lr;S.setAttribute(`position`,new G(v,3)),S.setAttribute(`color`,new G(y,3)),S.setAttribute(`uv`,new G(b,2)),S.setIndex(x),S.computeVertexNormals();let C=new q(S,n);C.receiveShadow=!0,C.name=`atmo-grid`,this.v.stage.add(C),this.v.roadMesh=d,this.v.terrainMesh=C}async dress(e){let n=new Rs,r=(e,r)=>new Promise((i,a)=>{n.load(e,e=>{e.wrapS=t,e.wrapT=t,e.colorSpace=r?He:``,e.anisotropy=4,i(e)},void 0,a)}),i=this.titan?`titan`:`venus`,a=this.titan?`ground_diff.jpg`:`basalt_diff.jpg`,o=this.titan?`ground_nor.jpg`:`basalt_nor.jpg`,s=this.titan?`cobble_diff.jpg`:`slab_diff.jpg`,c=this.titan?`cobble_nor.jpg`:`slab_nor.jpg`,[l,u,d,f]=await Promise.all([r(`${bh}/${i}/${a}`,!0),r(`${bh}/${i}/${o}`,!1),r(`${bh}/${i}/${s}`,!0),r(`${bh}/${i}/${c}`,!1)]);this.stale()||(this.groundMat&&(this.groundMat.map=l,this.groundMat.normalMap=u,this.groundMat.normalScale.set(.55,.55),this.groundMat.needsUpdate=!0),this.rockMat?(this.rockMat.map=d,this.rockMat.normalMap=f,this.rockMat.normalScale.set(this.titan?.7:.55,this.titan?.7:.55),this.rockMat.needsUpdate=!0):this.rockMat=new X({color:this.look.rockTint,vertexColors:this.titan,map:d,normalMap:f,normalScale:new B(this.titan?.7:.55,this.titan?.7:.55),roughness:this.titan?.97:.9,metalness:this.titan?0:.04}),this.groundDone=!0,this.rocksDone||this.addRocks())}addRocks(){if(this.rocksDone)return;let e=this.v,t=this.world,n=this.look;this.rockMat||=new X({color:n.rockTint,vertexColors:this.titan,roughness:this.titan?.97:.9,metalness:this.titan?0:.04});let r=this.rockMat,i=Array.from({length:4},(e,t)=>this.titan?Dh(t):Oh(t)),a=new jn,o=new W,s=t.hazards.filter(e=>e.kind===`stone`),c=Array.from({length:4},()=>[]);s.forEach((e,t)=>{let n=t%4;if(this.titan){let r=e.radius*1.85;c[n].push({x:e.x,z:e.z,sx:r*(.95+wh(t*1.3)*.25),sy:r*(.64+wh(t*2.1)*.22),sz:r*(.9+wh(t*3.7)*.25),rx:(wh(t*4.1)-.5)*.22,ry:wh(t*5.3)*Math.PI*2,rz:(wh(t*6.7)-.5)*.22,yOff:r*.03,c:.88+wh(t*7.9)*.14})}else{let r=e.radius*2;c[n].push({x:e.x,z:e.z,sx:r*(1.05+wh(t*1.7)*.35),sy:r*(.78+wh(t*2.9)*.42),sz:r*(.92+wh(t*3.1)*.32),rx:(wh(t*4.3)-.5)*.32,ry:wh(t*5.9)*Math.PI*2,rz:(wh(t*6.1)-.5)*.32,yOff:r*.06,c:.84+wh(t*8.3)*.26})}});let l=Ch(this.titan?313:419),u=this.titan?0:1900;for(let e=0;e<u;e++){let n=t.samples[Math.floor(l()*t.samples.length)],r=(l()*2-1)*30,i=n.x+n.lx*r+n.tx*(l()-.5)*4,a=n.z+n.lz*r+n.tz*(l()-.5)*4,o=mp(t,i,a).dist,s=this.titan?.07+l()**2.1*.4:.14+l()**1.8*.62;if(s>.13&&o<t.halfWidth+.4||o<t.halfWidth-1.2&&s>.09)continue;let u=e%4;this.titan?c[u].push({x:i,z:a,sx:s*(1.85+l()*.65),sy:s*(1.15+l()*.45),sz:s*(1.6+l()*.6),rx:(l()-.5)*.28,ry:l()*Math.PI*2,rz:(l()-.5)*.28,yOff:s*.04,c:.86+l()*.26}):c[u].push({x:i,z:a,sx:s*(2.1+l()*.9),sy:s*(.95+l()*.55),sz:s*(1.75+l()*.85),rx:(l()-.5)*.3,ry:l()*Math.PI*2,rz:(l()-.5)*.3,yOff:s*.05,c:.78+l()*.32})}if(this.titan){for(let e of i){let t=e.attributes.position,n=new Float32Array(t.count*3);e.computeBoundingBox();let r=e.boundingBox;for(let e=0;e<t.count;e++){let i=(t.getY(e)-r.min.y)/Math.max(1e-6,r.max.y-r.min.y),a=.48+.52*Nt.smoothstep(i,.15,.72);n[e*3]=n[e*3+1]=n[e*3+2]=a}e.setAttribute(`color`,new G(n,3))}this.cobbles=new yh(e,t,r,(e,t,n)=>this.visualHeight(e,t,n))}for(let s=0;s<4;s++){let l=c[s];if(!l.length)continue;let u=new Ii(i[s],r,l.length);l.forEach((e,n)=>{let r=mp(t,e.x,e.z).dist;if(a.position.set(e.x,this.visualHeight(e.x,e.z,r)+e.yOff,e.z),a.rotation.set(e.rx,e.ry,e.rz),a.scale.set(e.sx,e.sy,e.sz),a.updateMatrix(),u.setMatrixAt(n,a.matrix),this.titan)o.setRGB(e.c,e.c*.985,e.c*.95);else{let t=.93+(e.c-.78)*.35;o.setRGB(t,t,t)}u.setColorAt(n,o)}),u.castShadow=n.castShadow,u.receiveShadow=!0,u.name=this.titan?`titan-cobble`:`venus-slab`,u.instanceMatrix.needsUpdate=!0,u.instanceColor&&(u.instanceColor.needsUpdate=!0),u.computeBoundingSphere(),e.stage.add(u)}this.rocksDone=!0}mountCars(){let e=this.v;this.turbines=[];for(let t of Jf){let n=e.cars.get(t.id);n&&e.stage.remove(n.group);let r=this.titan?Th(t.paint):Eh(t.paint);e.stage.add(r.group),r.group.visible=!1,e.cars.set(t.id,r),e.spin.has(t.id)||e.spin.set(t.id,0),r.turbine&&this.turbines.push(r.turbine)}}tick(e,t=0){if(!this.titan&&this.turbines.length>0){let e=t*1.8;for(let t of this.turbines)t.rotation.y=e}}},Ah=class extends Ep{constructor(e){console.warn(`RGBELoader has been deprecated. Please use HDRLoader instead.`),super(e)}},jh=`/assets/woods`;function Mh(e){return e.id===`hillclimb`}function Nh(e){let t=e>>>0;return()=>{t=t+1831565813>>>0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function Ph(e,t){let n=Math.sin(e*127.1+t*311.7)*43758.5453123;return n-Math.floor(n)}function Fh(e,t){let n=Math.floor(e),r=Math.floor(t),i=e-n,a=t-r,o=i*i*(3-2*i),s=a*a*(3-2*a),c=Ph(n,r),l=Ph(n+1,r),u=Ph(n,r+1),d=Ph(n+1,r+1);return c+(l-c)*o+(u+(d-u)*o-(c+(l-c)*o))*s}function Ih(e,t){return .55*Fh(e,t)+.3*Fh(e*2.13+7.1,t*2.13-3.4)+.15*Fh(e*4.41-11.2,t*4.41+5.7)}function Lh(){let e=document.createElement(`canvas`);e.width=128,e.height=128;let t=e.getContext(`2d`),n=t.createRadialGradient(64,64,6,64,64,60);n.addColorStop(0,`rgba(222, 202, 170, 0.48)`),n.addColorStop(.45,`rgba(208, 188, 156, 0.22)`),n.addColorStop(1,`rgba(195, 175, 145, 0.0)`),t.fillStyle=n,t.fillRect(0,0,128,128);let r=new da(e);return r.colorSpace=He,r}function Rh(){let e=document.createElement(`canvas`);e.width=512,e.height=256;let r=e.getContext(`2d`),i=r.createImageData(512,256),a=i.data;for(let e=0;e<256;e++){let t=1-e/255,n=Math.max(0,(t-.48)/.52),r=198-n*104,i=216-n*64,o=238-n*14;for(let t=0;t<512;t++){let s=t/512*Math.PI*2,c=Math.cos(s)*(2.6-n*1.4),l=Math.sin(s)*(2.6-n*1.4),u=Ih(c*1.3+4.2,l*1.3-1.7+n*2.5),d=Ih(c*3.1-2.4,l*3.1+5.1+n*4),f=Math.max(0,Math.min(1,(u*.72+d*.28-.42)*2.6))*Math.sin(Math.min(1,n*1.3)*Math.PI*.85),p=Math.min(255,r*(1-f*.78)+244*f*.78),m=Math.min(255,i*(1-f*.78)+247*f*.78),h=Math.min(255,o*(1-f*.78)+252*f*.78),g=(e*512+t)*4;a[g]=p,a[g+1]=m,a[g+2]=h,a[g+3]=255}}r.putImageData(i,0,0);let o=new da(e);return o.colorSpace=He,o.wrapS=t,o.wrapT=n,o}function zh(){let e=document.createElement(`canvas`),t=document.createElement(`canvas`);e.width=t.width=128,e.height=t.height=128;let n=e.getContext(`2d`),r=t.getContext(`2d`);n.fillStyle=`#4c5c32`,n.fillRect(0,0,128,128),r.fillStyle=`#000000`,r.fillRect(0,0,128,128);let i=Nh(2026);for(let e=0;e<64;e++){let e=18+i()*92,t=36+i()*76,a=(i()-.5)*48,o=1.4+i()*1.8,s=.7+i()*.45,c=i()>.72,l=Math.min(255,Math.round((c?115:68+i()*24)*s)),u=Math.min(255,Math.round((c?104:90+i()*28)*s)),d=Math.min(255,Math.round((c?60:44+i()*16)*s)),f=(n,r)=>{n.fillStyle=r,n.beginPath(),n.moveTo(e-o,127),n.quadraticCurveTo(e+a*.45-o*.4,127-t*.55,e+a,127-t),n.quadraticCurveTo(e+a*.45+o*.4,127-t*.55,e+o,127),n.closePath(),n.fill()};f(n,`rgb(${l},${u},${d})`),f(r,`#ffffff`)}let a=new da(e);return a.colorSpace=He,{diff:a,alpha:new da(t)}}var Bh=class{host;world;disposables=[];group=new U;skyDome=null;dustMesh=null;dustBase=[];readyResolve;readyPromise;pending=0;constructor(e,t){this.host=e,this.world=t,this.readyPromise=new Promise(e=>{this.readyResolve=e})}build(){let{scene:e,renderer:r,sun:i,hemi:a,sunDir:o}=this.host;this.group.name=`hillclimb`,e.add(this.group),o.set(.45,.76,-.46).normalize(),i.color.setHex(16774368),i.intensity=2.75,a.color.setHex(13427445),a.groundColor.setHex(7365190),a.intensity=1.25,e.fog=new zn(13425382,.0011),r.toneMappingExposure=1.12,this.skyDome=this.buildSkyDome(),this.group.add(this.skyDome),this.host.dome=this.skyDome,this.loadEnv();let s=new Rs,c=(e,n,r)=>{this.pending++;let i=s.load(e,()=>this.doneOne(),void 0,()=>this.doneOne());return n&&(i.colorSpace=He),r&&(i.wrapS=i.wrapT=t,i.repeat.set(r[0],r[1])),i.anisotropy=4,this.disposables.push(i),i},l=c(`${jh}/ground/stone_diff.jpg`,!0,[52,52]),u=c(`${jh}/ground/stone_nor.jpg`,!1,[52,52]),d=c(`${jh}/ground/stone_rough.jpg`,!1,[52,52]),f=c(`${jh}/trees/fir_branch_diff.jpg`,!0),p=c(`${jh}/trees/fir_branch_alpha.jpg`,!1);for(let e of[f,p])e.wrapS=n,e.wrapT=n;this.buildTerrain(l,u,d),this.buildDistantRidgeline(),this.buildConifers(f,p),this.buildGrassAndScrub(),this.buildSmoothRocks(l,u),this.loadHeroRocksGlb(),this.dustMesh=this.buildDustPlume(),this.group.add(this.dustMesh),this.pending===0&&this.readyResolve()}whenReady(){return this.readyPromise}doneOne(){this.pending=Math.max(0,this.pending-1),this.pending===0&&this.readyResolve()}loadEnv(){this.pending++;let e=new Yc(this.host.renderer);e.compileEquirectangularShader(),new Ah().load(`${jh}/sky/woods_env_1k.hdr`,t=>{let n=e.fromEquirectangular(t).texture;t.dispose(),e.dispose(),this.host.scene.environment=n,this.host.scene.environmentIntensity=.85,this.disposables.push(n),this.doneOne()},void 0,()=>{e.dispose(),this.doneOne()})}buildSkyDome(){let e=Rh(),t=new Bo(760,32,20),n=new $r({map:e,side:1,depthWrite:!1,fog:!1});this.disposables.push(e,t,n);let r=new q(t,n);return r.renderOrder=-10,r}buildDistantRidgeline(){let e=[],t=[],n=[],r=new W(4612414),i=new W(6257518),a=new W(10269896),o=new W;for(let n=0;n<=4;n++){let s=n/4,c=290+s*340;for(let l=0;l<=128;l++){let u=l/128*Math.PI*2,d=Math.cos(u)*c,f=Math.sin(u)*c,p=Math.sin(u*3+.6)*26+Math.sin(u*7-1.2)*14+Math.cos(u*11+2.1)*7+Ih(d*.008,f*.008)*32,m=n===0?-18:22+s*82+p*Math.sin(s*Math.PI*.85);e.push(d,m,f),o.copy(r).lerp(i,s*.65).lerp(a,s**1.35*.68),t.push(o.r,o.g,o.b)}}for(let e=0;e<4;e++)for(let t=0;t<128;t++){let r=e*129+t,i=r+129;n.push(r,i,r+1,r+1,i,i+1)}let s=new Lr;s.setAttribute(`position`,new K(e,3)),s.setAttribute(`color`,new K(t,3)),s.setIndex(n),s.computeVertexNormals();let c=new X({vertexColors:!0,roughness:.96,metalness:0});this.disposables.push(s,c),this.group.add(new q(s,c))}buildTerrain(e,t,n){let r=new zo(640,640,152,152);r.rotateX(-Math.PI/2);let i=r.attributes.position,a=new Float32Array(i.count*3),o=new W(13285014),s=new W(9929577),c=new W(14599320),l=new W(4418856),u=new W(6584891),d=new W(8672564),f=new W(8152139),p=new W;for(let e=0;e<i.count;e++){let t=i.getX(e),n=i.getZ(e),r=Q(this.world,t,n);i.setY(e,r);let m=mp(this.world,t,n),h=Math.abs(m.dist),g=Ih(t*.04,n*.04),_=Ih(t*.11+13.7,n*.11-8.3),v=Ih(t*.25-4.2,n*.25+6.1),y=Math.max(0,Math.min(1,1-(h-(this.world.halfWidth-.8))/2.6)),b=Math.exp(-(((h-1.15)/.55)**2)),x=m.s>=225&&m.s<=276?Math.max(0,Math.min(1,1-Math.abs(m.s-250)/26)):0;p.copy(f);let S=Math.max(0,Math.min(1,(g-.28)*2.4));p.lerp(l,S*(.68+.32*_));let C=Math.max(0,Math.min(1,(_-.42)*2.2));p.lerp(u,C*.58);let w=Math.max(0,Math.min(1,(v-.54)*2.8))*(1-S*.45);p.lerp(d,w*.52);let T=o.clone().lerp(s,b*.42+v*.14);T.lerp(c,x*.78),p.lerp(T,y),x>.05&&h<22&&p.lerp(c,x*.62*(1-h/22));let E=.89+v*.22;a[e*3]=Math.min(1,p.r*E),a[e*3+1]=Math.min(1,p.g*E),a[e*3+2]=Math.min(1,p.b*E)}r.setAttribute(`color`,new G(a,3)),r.computeVertexNormals();let m=new X({map:e,normalMap:t,normalScale:new B(.85,.85),roughnessMap:n,roughness:.92,metalness:0,vertexColors:!0});this.disposables.push(r,m);let h=new q(r,m);h.receiveShadow=!0,this.group.add(h)}buildConifers(e,t){let n=Vp(!0);n.map=e,n.alphaMap=t,n.needsUpdate=!0;let r=new X({color:5390384,roughness:.94}),i=[n,r];this.disposables.push(n,r);let a=Nh(4109),o=zp.map(()=>[]),s=zp.map(()=>[]),c=(e,t)=>{let n=1e9,r=0;for(let i=0;i<this.world.samples.length;i+=2){let a=this.world.samples[i],o=e-a.x,s=t-a.z,c=o*o+s*s;c<n&&(n=c,r=a.s)}return{ad:Math.sqrt(n),nearS:r}};for(let e=0;e<this.world.samples.length;e+=2){let t=this.world.samples[e],n=t.s>=65&&t.s<=330,r=t.s>232&&t.s<268;for(let e of[-1,1]){let i=r?1:n?2:1;for(let s=0;s<i;s++){if(a()>(r?.35:n?.72:.42))continue;let i=(r?16.5:5.8+s*7.2)+a()*6,l=t.x+t.lx*e*i+(a()-.5)*3,u=t.z+t.lz*e*i+(a()-.5)*3,{ad:d,nearS:f}=c(l,u);if(!(d<this.world.halfWidth+2.6)&&!(f>228&&f<274&&d<16)){if(o[0].length+o[1].length>=130)break;o[Math.floor(a()*zp.length)].push({x:l,y:Q(this.world,l,u)-1.5,z:u,h:8.5+a()*8.5,r:.95+a()*.35,rot:a()*Math.PI*2,tiltX:(a()-.5)*.06,tiltZ:(a()-.5)*.06,shade:.78+a()*.34})}}}}for(let e=0;e<800&&s[0].length+s[1].length<90;e++){let e=(a()-.5)*460,t=(a()-.5)*460,{ad:n,nearS:r}=c(e,t);n<this.world.halfWidth+15||n>140||r>226&&r<276&&n<22||s[Math.floor(a()*zp.length)].push({x:e,y:Q(this.world,e,t)-1.7,z:t,h:9.5+a()*10.5,r:1+a()*.35,rot:a()*Math.PI*2,tiltX:(a()-.5)*.06,tiltZ:(a()-.5)*.06,shade:.72+a()*.36})}let l=new jn,u=new W,d=zp.map((e,t)=>Bp(t));for(let e of d)this.disposables.push(e);let f=(e,t)=>{for(let n=0;n<zp.length;n++){let r=e[n];if(r.length===0)continue;let a=new Ii(d[n],i,r.length);a.castShadow=t,a.receiveShadow=!0;for(let e=0;e<r.length;e++){let t=r[e];l.position.set(t.x,t.y,t.z),l.rotation.set(t.tiltX,t.rot,t.tiltZ),l.scale.set(t.h*t.r,t.h,t.h*t.r),l.updateMatrix(),a.setMatrixAt(e,l.matrix),u.setRGB(.56*t.shade,.76*t.shade,.46*t.shade),a.setColorAt(e,u)}a.instanceMatrix.needsUpdate=!0,a.instanceColor&&(a.instanceColor.needsUpdate=!0),this.group.add(a)}};f(o,!0),f(s,!1)}buildGrassAndScrub(){let{diff:e,alpha:t}=zh();this.disposables.push(e,t);let n=Nh(9917),r=[];for(let e=0;e<1800&&r.length<780;e++){let e=n()*this.world.length,t=Math.floor(e/this.world.length*this.world.samples.length)%this.world.samples.length,i=this.world.samples[t],a=n()<.5?-1:1,o=(e>228&&e<272?11.5:.7)+n()**1.35*26,s=a*(this.world.halfWidth+o),c=i.x+i.lx*s+(n()-.5)*1.6,l=i.z+i.lz*s+(n()-.5)*1.6;r.push({x:c,y:Q(this.world,c,l)-.14,z:l,sx:.75+n()*1.25,sy:.4+n()*.65,rot:n()*Math.PI,kind:n()})}let i=new zo(1,1);i.translate(0,.45,0);let a=new X({map:e,alphaMap:t,alphaTest:.35,roughness:.92,side:2}),o=new Ii(i,a,r.length*3);o.receiveShadow=!0;let s=new jn,c=new W;for(let e=0;e<r.length;e++){let t=r[e],i=.78+n()*.32;t.kind<.62?c.setRGB(.58*i,.76*i,.42*i):t.kind<.84?c.setRGB(.76*i,.74*i,.48*i):c.setRGB(.78*i,.52*i,.34*i);for(let r=0;r<3;r++)s.position.set(t.x,t.y,t.z),s.rotation.set((n()-.5)*.22,t.rot+Math.PI/3*r,(n()-.5)*.22),s.scale.set(t.sx,t.sy,1),s.updateMatrix(),o.setMatrixAt(e*3+r,s.matrix),o.setColorAt(e*3+r,c)}o.instanceMatrix.needsUpdate=!0,o.instanceColor&&(o.instanceColor.needsUpdate=!0),this.disposables.push(i,a),this.group.add(o)}buildSmoothRocks(e,t){let n=Nh(7331),r=[];for(let e of this.world.hazards)r.push({x:e.x,y:Q(this.world,e.x,e.z)-e.radius*.3,z:e.z,sx:e.radius*1.1,sy:e.radius*.65,sz:e.radius*1,rx:n()*Math.PI,ry:n()*Math.PI,rz:n()*Math.PI,pale:.72+n()*.25});for(let e=0;e<520&&r.length<380;e++){let e=n()*this.world.length,t=Math.floor(e/this.world.length*this.world.samples.length)%this.world.samples.length,i=this.world.samples[t],a=(n()<.5?-1:1)*(this.world.halfWidth-.1+n()*18),o=i.x+i.lx*a,s=i.z+i.lz*a,c=e>=228&&e<=272,l=c?.14+n()*.24:.12+n()*.22;r.push({x:o,y:Q(this.world,o,s)-l*.36,z:s,sx:l*(.9+n()*.5),sy:l*(.45+n()*.35),sz:l*(.85+n()*.5),rx:n()*Math.PI,ry:n()*Math.PI,rz:n()*Math.PI,pale:c?.92+n()*.2:.68+n()*.28})}let i=new Bo(1,7,5),a=i.attributes.position;for(let e=0;e<a.count;e++){let t=a.getX(e),n=a.getY(e),r=a.getZ(e),i=.85+.26*Ph(t*4.3+n*2.1,r*3.7-n*2.9);a.setXYZ(e,t*i,n*i,r*i)}i.computeVertexNormals();let o=new X({map:e,normalMap:t,roughness:.92,metalness:0}),s=new Ii(i,o,r.length);s.receiveShadow=!0;let c=new jn,l=new W;for(let e=0;e<r.length;e++){let t=r[e];c.position.set(t.x,t.y,t.z),c.rotation.set(t.rx,t.ry,t.rz),c.scale.set(t.sx,t.sy,t.sz),c.updateMatrix(),s.setMatrixAt(e,c.matrix),l.setRGB(.68*t.pale,.62*t.pale,.52*t.pale),s.setColorAt(e,l)}s.instanceMatrix.needsUpdate=!0,s.instanceColor&&(s.instanceColor.needsUpdate=!0),this.disposables.push(i,o),this.group.add(s)}loadHeroRocksGlb(){this.pending++,new Kd().load(`${jh}/models/rock_moss_set_01.glb`,e=>{let t=[];e.scene.traverse(e=>{e.isMesh&&t.push(e)});let n=t[0];if(n){let e=Nh(5501),t=new Ii(n.geometry,n.material,10);t.castShadow=!1,t.receiveShadow=!0;let r=new jn;for(let n=0;n<10;n++){let i=95+n/10*185+(e()-.5)*6,a=Math.floor(i/this.world.length*this.world.samples.length)%this.world.samples.length,o=this.world.samples[a],s=(n%2==0?-1:1)*(this.world.halfWidth+2.2+e()*9.5),c=o.x+o.lx*s,l=o.z+o.lz*s,u=.8+e()*.95;r.position.set(c,Q(this.world,c,l)-.3*u,l),r.rotation.set(0,e()*Math.PI*2,0),r.scale.setScalar(u),r.updateMatrix(),t.setMatrixAt(n,r.matrix)}t.instanceMatrix.needsUpdate=!0,this.group.add(t),this.disposables.push(n.geometry)}this.doneOne()},void 0,()=>this.doneOne())}buildDustPlume(){let e=Lh(),t=new zo(1.15,1.15),n=new $r({map:e,transparent:!0,opacity:.42,depthWrite:!1,side:2});for(let e=0;e<16;e++){let t=e%2==0?-.78:.78,n=Math.floor(e/2);this.dustBase.push({x:t+(n%3-1)*.16,y:.32+n*.14,z:2.35+n*.32,s:.75+n*.2})}let r=new Ii(t,n,this.dustBase.length);return r.frustumCulled=!1,this.disposables.push(e,t,n),r}updateDust(e,t){if(!this.dustMesh)return;let n=e.find(e=>e.id===t)??e[0];if(!n){this.dustMesh.visible=!1;return}let r=n.pitch>.22||Math.abs(n.v)>2.5;if(this.dustMesh.visible=r,!r)return;let i=Math.min(1,Math.max(.25,Math.abs(n.v)/6+n.pitch*.9)),a=new jn,o=new Pt().setFromEuler(new mn(n.pitch,n.yaw,0,`YXZ`)),s=new V;for(let e=0;e<this.dustBase.length;e++){let t=this.dustBase[e];s.set(t.x,t.y,t.z).applyQuaternion(o),a.position.set(n.x+s.x,n.h+s.y,n.z+s.z),a.quaternion.copy(this.host.camera.quaternion),a.scale.setScalar(t.s*i),a.updateMatrix(),this.dustMesh.setMatrixAt(e,a.matrix)}this.dustMesh.instanceMatrix.needsUpdate=!0}dispose(){this.host.scene.remove(this.group),this.host.dome===this.skyDome&&(this.host.dome=null);for(let e of this.disposables)e.dispose()}},Vh=`nasa`,Hh={terrain:`mars_rocky`,road:`mars_bedrock`,albedoGain:[.17,.2,.245],envIntensity:.4,normalScale:1,roadBlend:[.6,2.6],sunAzPhoto:164,bandEl:[20,-12],fog:[.4044,.3487,.2851]},Uh={layers:[`dust`,`sand`,`bedrock`,`pebble`],tiles:[8,9,8,5],splatRes:.5,macro:[.8,1.2],roadK:.55,detail:.7};function Wh(){try{let e=new URLSearchParams(window.location.search).get(`marslook`);if(e===`nasa`||e===`classic`||e===`nasa_v2`)return e}catch{}return Vh}function Gh(e,r){try{let i=e.image,a=r.image,o=i.width,c=i.height;if(!o||!c||a.width!==o||a.height!==c)return null;let l=e=>{let t=document.createElement(`canvas`);t.width=o,t.height=c;let n=t.getContext(`2d`,{willReadFrequently:!0});return n.drawImage(e,0,0),{c:t,g:n,d:n.getImageData(0,0,o,c)}},u=l(i),d=l(a).d.data,f=new Float32Array(o*c*3),p=new Float32Array(o*c);for(let e=0;e<o*c;e++){let t=d[e*4]/255;p[e]=t,f[e*3]=u.d.data[e*4]*t,f[e*3+1]=u.d.data[e*4+1]*t,f[e*3+2]=u.d.data[e*4+2]*t}let m=(e,t)=>{let n=new Float32Array(e.length);for(let r=0;r<c;r++)for(let i=0;i<t;i++){let a=0;for(let n=-48;n<=48;n++)a+=e[(r*o+(n+o)%o)*t+i];for(let s=0;s<o;s++)n[(r*o+s)*t+i]=a*.010309278350515464,a+=e[(r*o+(s+48+1)%o)*t+i]-e[(r*o+(s-48+o)%o)*t+i]}return n},h=m(m(f,3),3),g=m(m(p,1),1),_=u.d;for(let e=0;e<o;e++){let t=-1;for(let n=0;n<c;n++)if(d[(n*o+e)*4]>128){t=n;break}if(!(t<0))for(let n=t+10;n<c;n++){let r=n*o+e,i=Math.min(1,(n-t-10)/50),a=i*i*(3-2*i),s=g[r];if(!(s<.05))for(let e=0;e<3;e++){let t=h[r*3+e]/s;_.data[r*4+e]=_.data[r*4+e]*(1-a)+t*a}}}u.g.putImageData(_,0,0);let v=new da(u.c);return v.wrapS=t,v.wrapT=n,v.colorSpace=``,v.generateMipmaps=!1,v.minFilter=s,v.magFilter=s,v}catch(e){return console.warn(`mars horizon seam softening skipped`,e),null}}function Kh(e){return Hh.sunAzPhoto-Math.atan2(e.sun[2],e.sun[0])*180/Math.PI}var qh=`
  uniform float azOff;
  float azU(vec3 d) { return fract((degrees(atan(d.z, d.x)) + azOff + 180.0) / 360.0); }
  float elDeg(vec3 d) { return degrees(asin(clamp(d.y, -1.0, 1.0))); }
`;function Jh(e){let t=e>>>0;return()=>{t|=0,t=t+1831565813|0;let e=Math.imul(t^t>>>15,1|t);return e=e+Math.imul(e^e>>>7,61|e)^e,((e^e>>>14)>>>0)/4294967296}}function Yh(e,t){let n=new U,r=new Qo({color:e,metalness:t===`race`?.72:.4,roughness:t===`rover`?.68:.36,clearcoat:t===`race`?.65:.2,clearcoatRoughness:.35}),i=new X({color:1711134,roughness:.72,metalness:.25}),a=new Qo({color:10137526,metalness:.08,roughness:.06,transparent:!0,opacity:.5}),o=new X({color:2757136,emissive:0,roughness:.5}),s=[],c=[],l=t===`race`?.36:t===`suv`?.42:.31,u=new Y(l,l,t===`race`?.32:.28,16);u.rotateZ(Math.PI/2);let d=new X({color:1315860,roughness:.92}),f=(e,t,r,i)=>{let a=new q(u,d);if(a.castShadow=!0,i){let i=new U;i.position.set(e,t,r),i.add(a),n.add(i),c.push(i)}else a.position.set(e,t,r),n.add(a);s.push(a)},p=e=>(e.castShadow=!0,n.add(e),e);if(t===`rover`){p(Xh(1.72,.26,2.55,r,0,.7,0)),p(Xh(1.1,.2,1.7,i,0,.48,.05)),p(Xh(1.3,.04,1.45,new X({color:2371652,metalness:.55,roughness:.35}),0,.88,.1)),p(new q(new Y(.035,.05,1.05,8),i)).position.set(.1,1.4,.45),p(Xh(.32,.14,.22,r,.1,1.95,.28)),p(Xh(.16,.08,.1,i,.1,1.95,.12));for(let e of[-.98,.98])for(let t of[-.95,.05,.95])f(e,.31,t,t<-.4)}else if(t===`suv`){p(Xh(1.88,.58,4.5,r,0,.88,.05)),p(Xh(1.72,.62,2.05,a,0,1.42,.35));let e=p(Xh(1.78,.16,1.2,r,0,1.08,-1.5));e.rotation.x=-.1;let t=new q(new Y(.32,.32,.16,14),d);t.rotation.x=Math.PI/2,t.position.set(0,1.05,2.28),p(t);for(let e of[-.98,.98])f(e,.42,-1.5,!0),f(e,.42,1.45,!1)}else{p(Xh(.78,.36,2.7,r,0,.4,.15)),p(Xh(.26,.14,1.45,r,0,.3,-1.75)),p(Xh(1.9,.05,.42,r,0,.2,-2.4)),p(Xh(.55,.22,1.15,r,-.62,.36,.15)),p(Xh(.55,.22,1.15,r,.62,.36,.15)),p(Xh(1.4,.045,.55,r,0,.98,1.85)),p(Xh(.05,.55,.08,i,-.38,.7,1.85)),p(Xh(.05,.55,.08,i,.38,.7,1.85));let e=new q(new Vo(.26,.028,8,18,Math.PI),i);e.rotation.z=Math.PI,e.rotation.y=Math.PI/2,e.position.set(0,.72,-.2),p(e);for(let e of[-1.02,1.02])f(e,.36,-1.45,!0),f(e,.36,1.25,!1)}for(let e of t===`race`?[-.28,.28]:[-.55,.55])p(Xh(t===`race`?.16:.22,.06,.05,o,e,t===`rover`?.72:.85,t===`race`?1.55:1.9));return n.traverse(e=>{let t=e;t.isMesh&&(t.castShadow=!0)}),{group:n,wheels:s,steered:c,lampMat:o,brakeMats:[]}}function Xh(e,t,n,r,i,a,o){let s=new q(new J(e,t,n),r);return s.position.set(i,a,o),s}function Zh(e,t,n){return Math.max(t,Math.min(n,e))}var Qh=class{renderer;scene=new Bn;camera;stage=new U;sun;hemi;dome=null;cars=new Map;rolled=new Map;vehicleTemplates=new Map;spin=new Map;extraCars=new Map;hidden=new Set;syncedCars=new Set;placedCars=new WeakSet;focus=new V;look=new V;desired=new V;sunDir=new V(.4,.6,.2);orbitYaw=0;orbitLift=0;ready=!1;world=null;pmrem;envTex=null;terrainMesh=null;roadMesh=null;dressGen=0;rockGeo=null;shrubGeo=null;fernGeo=null;rockMat=null;shrubMat=null;fernMat=null;hillGeo=null;hillMat=null;pebbleGeo=null;pebbleMat=null;bushGeo=null;bushMat=null;keepGeo=new Set;keepMat=new Set;eyeRenderer=null;eyeCam=new Qs(62,16/9,.15,800);eyeFocus=null;groundReady=!1;skyReady=!1;texCache=new Map;marsLook=Wh();woodsLook=Up();suvLook=rm();raceLook=Tm();circuitLook=Im();circuit=null;suvV4Tex=null;woods=null;eyeV3=!1;space=null;atmo=null;hillclimb=null;eyeShadows=!1;constructor(e){this.renderer=new Rd({canvas:e,antialias:!0,alpha:!1,preserveDrawingBuffer:!0}),this.renderer.setPixelRatio(Math.min(1.25,window.devicePixelRatio||1)),this.renderer.setSize(e.clientWidth||1280,e.clientHeight||720,!1),this.renderer.outputColorSpace=He,this.renderer.toneMapping=4,this.renderer.shadowMap.enabled=!0,this.camera=new Qs(42,16/9,.15,900),this.camera.position.set(0,8,24),this.scene.add(this.stage),this.sun=new ac(16773858,5.2),this.sun.castShadow=!0,this.sun.shadow.mapSize.set(1024,1024),this.sun.shadow.bias=-25e-5,this.sun.shadow.normalBias=.04,this.sun.shadow.camera.left=-55,this.sun.shadow.camera.right=55,this.sun.shadow.camera.top=55,this.sun.shadow.camera.bottom=-55,this.sun.shadow.camera.near=2,this.sun.shadow.camera.far=220,this.scene.add(this.sun),this.scene.add(this.sun.target),this.hemi=new Bs(14015458,4864044,.85),this.scene.add(this.hemi),this.pmrem=new Yc(this.renderer),this.envTex=this.pmrem.fromScene(new zd,.04).texture,this.scene.environment=this.envTex,this.preloadAssets()}setSize(e,t){let n=Math.max(2,e),r=Math.max(2,t);this.renderer.setSize(n,r,!1),this.camera.aspect=n/Math.max(1,r),this.camera.updateProjectionMatrix()}setWorld(e){this.syncedCars.clear(),this.clearStage(),this.woods?.dispose(),this.woods=null,this.circuit?.dispose(),this.circuit=null,this.space?.dispose(),this.space=null,this.atmo?.dispose(),this.atmo=null,this.hillclimb?.dispose(),this.hillclimb=null;let t=this.woodsV2(e);if(this.applyRenderLook(this.woodsV3(e)),Wm(e)){this.setSpaceWorld(e);return}if(xh(e)){this.setAtmoWorld(e);return}if(Mh(e)){this.setHillclimbWorld(e);return}this.camera.far=900,this.camera.updateProjectionMatrix(),this.eyeCam.far=800,this.scene.environment=this.envTex,this.scene.environmentIntensity=1,this.sun.intensity=5.2;let n=this.nasaLook(e),r=new W(e.horizon);n&&r.setRGB(Hh.fog[0],Hh.fog[1],Hh.fog[2],Ue),this.scene.background=r.clone(),this.scene.fog=new zn(r,e.fog),this.renderer.toneMappingExposure=e.exposure,this.sun.color.set(e.sunColor),this.sunDir.set(e.sun[0],e.sun[1],e.sun[2]).normalize(),e.id===`hellas`?(this.hemi.color.set(`#f0b090`),this.hemi.groundColor.set(`#9a4528`),this.hemi.intensity=.55):(this.hemi.color.set(e.zenith),this.hemi.groundColor.set(e.soilA[0],e.soilA[1],e.soilA[2]),this.hemi.intensity=.85);let i=new Bo(520,32,16),a=new Xo({side:1,depthWrite:!1,uniforms:{horizon:{value:new W(e.horizon)},zenith:{value:new W(e.zenith)},sunDir:{value:this.sunDir.clone()},sunColor:{value:new W(e.sunColor)},skyMap:{value:null},useSky:{value:0},azOff:{value:Kh(e)}},vertexShader:`
        varying vec3 vDir;
        void main() {
          vDir = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,fragmentShader:`
        varying vec3 vDir;
        uniform vec3 horizon;
        uniform vec3 zenith;
        uniform vec3 sunDir;
        uniform vec3 sunColor;
        uniform sampler2D skyMap;
        uniform float useSky;
        ${qh}
        void main() {
          vec3 dir = normalize(vDir);
          if (useSky > 0.5) {
            // nasa look: Navcam sky photo (raw display values; it carries its own sun glow, so no procedural sun)
            gl_FragColor = vec4(texture2D(skyMap, vec2(azU(dir), 0.5 + elDeg(dir) / 180.0)).rgb, 1.0);
            return;
          }
          float h = clamp(dir.y, 0.0, 1.0);
          vec3 col = mix(horizon, zenith, smoothstep(0.0, 0.62, h));
          float sun = pow(max(dot(dir, normalize(sunDir)), 0.0), 1200.0);
          float glow = pow(max(dot(dir, normalize(sunDir)), 0.0), 5.0);
          col += sunColor * sun * 1.4;
          col += sunColor * glow * 0.28;
          gl_FragColor = vec4(col, 1.0);
        }
      `});this.dome=new q(i,a),this.dome.frustumCulled=!1,this.dome.renderOrder=-1,this.scene.add(this.dome),n&&this.addSky(e,this.dome),this.stage.add(this.terrain(e)),this.stage.add(this.corridor(e));let o=new X({color:15130838,roughness:.55});for(let n of t?[]:[-1,1]){let t=new q(this.offsetStrip(e,n*(e.halfWidth-.55),.16,.06),o);t.receiveShadow=!0,this.stage.add(t)}this.addHazards(e),e.id===`hellas`&&this.addRegolith(e),e.trees&&!t&&this.addTrees(e),t||this.addFords(e),e.wall!=null&&e.id===`circuit`&&this.addBarriers(e),this.addFinish(e),t&&(this.woods=new Qp(this,e),this.woods.build()),e.id===`circuit`&&this.circuitLook===`circuit_v2`&&(this.circuit=new Bm(this,e),this.circuit.build()),this.cars.clear(),this.spin.clear(),this.rolled.clear(),this.mountCars(e),this.currentWorld(e),this.ready=!0,this.dress(e),this.applyLibrary()}setSpaceWorld(e){this.space=new ah(this,e),this.currentWorld(e),this.space.build(),this.addFinish(e),this.cars.clear(),this.spin.clear(),this.rolled.clear(),this.mountCars(e),this.ready=!0,this.dress(e),this.applyLibrary()}setAtmoWorld(e){this.atmo=new kh(this,e),this.currentWorld(e),this.atmo.build(),this.addFinish(e),this.cars.clear(),this.spin.clear(),this.rolled.clear(),this.mountCars(e),this.ready=!0,this.dress(e),this.applyLibrary()}setHillclimbWorld(e){this.hillclimb=new Bh(this,e),this.currentWorld(e),this.hillclimb.build(),this.addFinish(e),this.cars.clear(),this.spin.clear(),this.rolled.clear(),this.mountCars(e),this.ready=!0,this.dress(e),this.applyLibrary()}currentWorld(e){this.world=e}terrain(e){let t=1/0,n=-1/0,r=1/0,i=-1/0;for(let a of e.samples)t=Math.min(t,a.x),n=Math.max(n,a.x),r=Math.min(r,a.z),i=Math.max(i,a.z);return t-=70,n+=70,r-=70,i+=70,this.terrainWorld(e,t,n,r,i,56)}terrainWorld(e,t,n,r,i,a){let o=new Lr,s=a+1,c=a+1,l=new Float32Array(s*c*3),u=new Float32Array(s*c*3),d=new Float32Array(s*c),f=new W,p=n-t,m=i-r;for(let n=0;n<c;n++)for(let i=0;i<s;i++){let o=t+i/a*p,c=r+n/a*m,h=Q(e,o,c),g=n*s+i;l[g*3]=o,l[g*3+1]=h,l[g*3+2]=c;let _=mp(e,o,c),v=_.roadH-h,y=(Math.sin(o*.07)*Math.cos(c*.055)+1)*.5,b=v>.12?Math.min(.62,(v-.12)*.55):0;_.dist<e.halfWidth+.3?e.road:y>.45?e.soilA:e.soilB;let x=Math.max(.28,1-b*.85);f.setRGB(x,x,x),u[g*3]=f.r,u[g*3+1]=f.g,u[g*3+2]=f.b,d[g]=_.ground===1?.85:_.ground===2?.4:0}let h=new Float32Array(s*c*2),g=e.id===`hellas`?7:14;for(let e=0;e<s*c;e++)h[e*2]=l[e*3]/g,h[e*2+1]=l[e*3+2]/g;let _=[];for(let t=0;t<a;t++)for(let n=0;n<a;n++){let r=t*s+n;mp(e,(l[r*3]+l[(r+1)*3]+l[(r+s)*3])/3,(l[r*3+2]+l[(r+1)*3+2]+l[(r+s)*3+2])/3).dist<e.halfWidth+e.shoulder+1.5||_.push(r,r+s,r+1,r+1,r+s,r+s+1)}o.setAttribute(`position`,new G(l,3)),o.setAttribute(`color`,new G(u,3)),o.setAttribute(`aMud`,new G(d,1)),o.setAttribute(`uv`,new G(h,2)),o.setIndex(_),o.computeVertexNormals();let v=new q(o,new X({vertexColors:!0,roughness:1,metalness:0}));return v.receiveShadow=!0,v.name=`terrain`,this.terrainMesh=v,v}corridor(e){let t=[],n=e.samples.length,r=1.15;for(let i=0;i<n;i++){let a=e.samples[i],o=e.samples[(i+1)%n],s=Math.hypot(o.x-a.x,o.z-a.z)||r,c=Math.max(1,Math.round(s/r));for(let e=0;e<c;e++){let n=e/c,r=a.lx+(o.lx-a.lx)*n,i=a.lz+(o.lz-a.lz)*n,s=Math.hypot(r,i)||1;r/=s,i/=s,t.push({x:a.x+(o.x-a.x)*n,z:a.z+(o.z-a.z)*n,lx:r,lz:i})}}let i=e.halfWidth+e.shoulder+8,a=Math.max(2,Math.round(i*2/1.05)+1),o=t.length,s=new Float32Array(o*a*3),c=new Float32Array(o*a*3),l=new Float32Array(o*a),u=new Float32Array(o*a),d=new W;for(let n=0;n<o;n++){let r=t[n];for(let t=0;t<a;t++){let o=-i+t/(a-1)*i*2,f=r.x+r.lx*o,p=r.z+r.lz*o,m=Q(e,f,p),h=n*a+t;s[h*3]=f,s[h*3+1]=m,s[h*3+2]=p;let g=mp(e,f,p),_=g.roadH-m,v=_>.08?Math.min(1,(_-.08)*1.15):0,y=m>g.roadH+.08?.18:0,b=Math.max(.04,1-v*.96+y);d.setRGB(b,b,b),c[h*3]=d.r,c[h*3+1]=d.g,c[h*3+2]=d.b,l[h]=g.ground===1?1:g.ground===2?.45:0,u[h]=g.dist}}let f=[];for(let e=0;e<o;e++){let t=(e+1)%o;for(let n=0;n<a-1;n++){let r=e*a+n,i=t*a+n,o=r+1,s=i+1;f.push(r,i,o,o,i,s)}}let p=new Float32Array(o*a*2),m=e.id===`hellas`?6:8;for(let e=0;e<o*a;e++)p[e*2]=s[e*3]/m,p[e*2+1]=s[e*3+2]/m;let h=new Lr;h.setAttribute(`position`,new G(s,3)),h.setAttribute(`color`,new G(c,3)),h.setAttribute(`aMud`,new G(l,1)),h.setAttribute(`aDist`,new G(u,1)),h.setAttribute(`uv`,new G(p,2)),h.setIndex(f),h.computeVertexNormals();let g=new q(h,new X({vertexColors:!0,roughness:e.id===`circuit`?.78:.96,metalness:0,polygonOffset:!0,polygonOffsetFactor:-1,polygonOffsetUnits:-1}));return g.receiveShadow=!0,g.name=`road`,this.roadMesh=g,g}offsetStrip(e,t,n,r){let i=e.samples.length,a=new Float32Array(i*2*3),o=[],s=n/2;for(let n=0;n<i;n++){let i=e.samples[n];for(let[o,c]of[[0,-1],[1,1]]){let l=t+c*s,u=i.x+i.lx*l,d=i.z+i.lz*l,f=Q(e,u,d)+r;a[(n*2+o)*3]=u,a[(n*2+o)*3+1]=f,a[(n*2+o)*3+2]=d}}for(let e=0;e<i;e++){let t=(e+1)%i,n=e*2,r=e*2+1,a=t*2,s=t*2+1;o.push(n,a,r,r,a,s)}let c=new Lr;return c.setAttribute(`position`,new G(a,3)),c.setIndex(o),c.computeVertexNormals(),c}addHazards(e){let t=e.hazards.filter(e=>e.kind===`stone`);if(!t.length)return;let n=new Ii(new _a(1,0),new X({color:e.id===`hellas`?2760990:6969934,roughness:.94,metalness:.03}),t.length);n.castShadow=!0,n.receiveShadow=!0;let r=new jn,i=new W;t.forEach((t,a)=>{let o=Q(e,t.x,t.z),s=t.radius;r.position.set(t.x,o+s*.35,t.z),r.scale.set(s,s*.7,s),r.rotation.set(t.x*.2,t.z*.15,t.depth),r.updateMatrix(),n.setMatrixAt(a,r.matrix),e.id===`hellas`?i.setRGB(.18+a%4*.03,.1,.08):i.setRGB(.42,.36,.3),n.setColorAt(a,i)}),n.instanceMatrix.needsUpdate=!0,n.instanceColor&&(n.instanceColor.needsUpdate=!0),n.name=`stand-stone`,this.stage.add(n),this.addProps(e)}addProps(e){if(this.woodsV2(e))return;let t=new X({color:16777215,roughness:.92});this.tex(`/assets/ground/bark_diff.jpg`,!0).then(e=>{t.map=e,t.needsUpdate=!0}),this.tex(`/assets/ground/bark_nor.jpg`,!1).then(e=>{t.normalMap=e,t.needsUpdate=!0});for(let n of e.hazards){if(n.kind!==`log`)continue;let r=new Y(n.radius,n.radius*1.08,(n.span??1.2)*2,8);r.rotateZ(Math.PI/2);let i=new q(r,t);i.position.set(n.x,Q(e,n.x,n.z)+n.radius,n.z),i.rotation.y=n.yaw??0,i.castShadow=!0,this.stage.add(i)}}addFords(e){if(e.id!==`underwood`)return;let t=e.samples.length,n=[],r=-1;for(let i=0;i<t;i++){let t=e.samples[i].ground===2;t&&r<0&&(r=i),!t&&r>=0&&(n.push({a:r,b:i-1}),r=-1)}r>=0&&n.push({a:r,b:t-1});let i=new X({color:9067058,roughness:.06,metalness:.2,transparent:!0,opacity:.88}),a=e.halfWidth+.8;for(let t of n){if(t.b<=t.a)continue;let n=t.b-t.a+1,r=new Float32Array(n*2*3);for(let i=0;i<n;i++){let n=e.samples[t.a+i];for(let t of[-1,1]){let o=n.x+n.lx*t*a,s=n.z+n.lz*t*a,c=Q(e,o,s)+.04,l=i*2+(t<0?0:1);r[l*3]=o,r[l*3+1]=c,r[l*3+2]=s}}let o=[];for(let e=0;e<n-1;e++){let t=e*2;o.push(t,t+2,t+1,t+1,t+2,t+3)}let s=new Lr;s.setAttribute(`position`,new G(r,3)),s.setIndex(o),s.computeVertexNormals();let c=new q(s,i);c.name=`ford`,this.stage.add(c)}}addRegolith(e){let t=Jh(19),n=new Ii(new _a(1,0),new X({color:3811878,roughness:.95,metalness:.02}),380);n.castShadow=!0;let r=new jn,i=new W,a=0,o=e.samples;for(let s=0;s<1900&&a<380;s++){let s=o[Math.floor(t()*o.length)],c=(t()<.5?-1:1)*(e.halfWidth+1.2+t()*26),l=s.x+s.lx*c+s.tx*(t()-.5)*8,u=s.z+s.lz*c+s.tz*(t()-.5)*8;if(mp(e,l,u).dist<e.halfWidth+.6)continue;let d=.12+t()*(t()<.08?1.1:.42),f=Q(e,l,u);r.position.set(l,f+d*.28,u),r.scale.set(d*(.75+t()*.5),d*(.32+t()*.45),d*(.7+t()*.4)),r.rotation.set(t()*2,t()*3,t()),r.updateMatrix(),n.setMatrixAt(a,r.matrix);let p=.16+t()*.14;i.setRGB(p+.08,p*.55,p*.38),n.setColorAt(a,i),a++}n.count=a,n.instanceMatrix.needsUpdate=!0,n.instanceColor&&(n.instanceColor.needsUpdate=!0),n.name=`stand-stone`,this.stage.add(n)}addTrees(e){let n=Jh(5),r=[];for(let t=0;t<1400&&r.length<160;t++){let t=e.samples[Math.floor(n()*e.samples.length)],i=(n()<.5?-1:1)*(e.halfWidth+2.4+n()*14),a=t.x+t.lx*i+t.tx*(n()-.5)*3,o=t.z+t.lz*i+t.tz*(n()-.5)*3;mp(e,a,o).dist<e.halfWidth+2.2||r.push({x:a,z:o,h:7+n()*6,r:.11+n()*.1})}if(!r.length)return;let i=new Y(1,1.15,1,6);i.translate(0,.5,0);let a=new X({color:16777215,roughness:.94});this.tex(`/assets/ground/bark_diff.jpg`,!0).then(e=>{e.wrapS=t,e.wrapT=t,a.map=e,a.needsUpdate=!0}),this.tex(`/assets/ground/bark_nor.jpg`,!1).then(e=>{e.wrapS=t,e.wrapT=t,a.normalMap=e,a.needsUpdate=!0});let o=new Ii(i,a,r.length);o.castShadow=!0;let s=new jn;r.forEach((t,r)=>{let i=Q(e,t.x,t.z);s.position.set(t.x,i,t.z),s.scale.set(t.r,t.h,t.r),s.rotation.set((n()-.5)*.08,n()*6,(n()-.5)*.08),s.updateMatrix(),o.setMatrixAt(r,s.matrix)}),o.instanceMatrix.needsUpdate=!0,o.name=`stand-tree`,this.stage.add(o)}addBarriers(e){let t=e.samples.length,n=Math.floor(t/3)*2,r=new Ii(new J(.26,.7,3.5),new X({color:12960184,roughness:.7,metalness:.05}),n);r.castShadow=!0,r.receiveShadow=!0;let i=new jn,a=0;for(let n=0;n<t;n+=3){let t=e.samples[n];for(let n of[-1,1]){let o=n*(e.halfWidth+.15),s=t.x+t.lx*o,c=t.z+t.lz*o,l=Q(e,s,c)+.36;i.position.set(s,l,c),i.rotation.set(0,Math.atan2(-t.tx,-t.tz),0),i.updateMatrix(),r.setMatrixAt(a++,i.matrix)}}r.count=a,r.instanceMatrix.needsUpdate=!0,this.stage.add(r)}addFinish(e){let t=0,n=1/0;for(let r=0;r<e.samples.length;r++){let i=Math.abs(e.samples[r].s-48);i<n&&(n=i,t=r)}let r=e.samples[t],i=new X({color:14209736,roughness:.55}),a=new X({color:2762790,roughness:.6});for(let t of[-1,1]){let n=r.x+r.lx*t*(e.halfWidth+.4),i=r.z+r.lz*t*(e.halfWidth+.4),o=Q(e,n,i),s=new q(new Y(.08,.08,2.4,8),a);s.position.set(n,o+1.2,i),s.castShadow=!0,this.stage.add(s)}let o=new q(new J(.08,.08,e.halfWidth*2+.8),i),s=Q(e,r.x,r.z)+2.35;o.position.set(r.x,s,r.z),o.rotation.y=Math.atan2(-r.lx,-r.lz),this.stage.add(o)}orbitBy(e,t){this.orbitYaw+=e,this.orbitLift=Math.max(-2.4,Math.min(10,this.orbitLift+t))}setOrbit(e,t=0){this.orbitYaw=e,this.orbitLift=t}getOrbit(){return this.orbitYaw}sync(e,t,n,r,i=0){if(!this.ready)return;this.woods?.tick(i),this.space?.tick(e),this.atmo?.tick(e,i),this.hillclimb?.updateDust(e,1/60);let a;for(let n of e){let e=this.cars.get(n.id);if(!e)continue;this.placedCars.add(e.group);let i=n.h+.02;e.group.position.set(n.x,i,n.z),e.group.rotation.order=`YXZ`,e.group.rotation.y=n.yaw,e.group.rotation.x=n.pitch,e.group.rotation.z=-n.roll;let o;if(e.spinPerMetre!==void 0){let t=this.rolled.get(n.id),r=0;if(t){let e=n.x-t.x,i=n.z-t.z,a=Cp(n.yaw);e*e+i*i<25&&(r=e*a.fx+i*a.fz)}this.rolled.set(n.id,{x:n.x,z:n.z}),o=((this.spin.get(n.id)??0)+r*e.spinPerMetre)%(Math.PI*2)}else o=(this.spin.get(n.id)??0)+n.v/.33*r;this.spin.set(n.id,o);for(let t of e.wheels)t.rotation.x=o;for(let t of e.steered)t.rotation.y=n.wheel;e.lampMat.emissive.setHex(n.brake>.25?10103320:0);for(let t of e.brakeMats)t.emissive.setHex(n.brake>.25?16726562:1705220),t.emissiveIntensity=n.brake>.25?3:.35;n.id===t&&(a=n)}if(this.syncedCars=new Set(e.map(e=>e.id)),this.updateCarVisibility(),a||=e[0],this.eyeFocus=a??null,!a)return;let o=Cp(a.yaw),s=(e,t)=>this.world?Q(this.world,e,t):0,c=Math.cos(this.orbitYaw),l=Math.sin(this.orbitYaw),u=-o.fx*c+o.lx*l,d=-o.fz*c+o.lz*l;if(n===`field`){let t=0,n=0,i=0;for(let r of e)this.hidden.has(r.id)||(t+=r.x,n+=r.z,i++);i===0&&(t=a.x,n=a.z,i=1),t/=i,n/=i;let o=0;for(let r of e)this.hidden.has(r.id)||(o=Math.max(o,Math.hypot(r.x-t,r.z-n)));let c=Zh(14+o*1.7,22,900);this.desired.set(t+u*c*.55,s(t,n)+c,n+d*c*.55),this.camera.position.lerp(this.desired,1-Math.exp(-r*2.5)),this.camera.lookAt(t,s(t,n),n)}else if(n===`onboard`){let e=o.fx*c+o.lx*l,t=o.fz*c+o.lz*l;this.desired.set(a.x+o.fx*.4,a.h+1.25,a.z+o.fz*.4),this.look.set(a.x+e*24,a.h+1.05-a.pitch*6+this.orbitLift*.2,a.z+t*24),this.camera.position.lerp(this.desired,1-Math.exp(-r*8)),this.camera.lookAt(this.look)}else if(n===`high`)this.desired.set(a.x+u*16,a.h+16+this.orbitLift,a.z+d*16),this.camera.position.lerp(this.desired,1-Math.exp(-r*4)),this.camera.lookAt(a.x-u*6,a.h+.6,a.z-d*6);else{let e=12+Math.max(0,this.orbitLift)*.35,t=this.world?.id===`hillclimb`,n=t?a.h-Math.sin(a.pitch)*e*.62+3.6+this.orbitLift:a.h+5.2+this.orbitLift;this.desired.set(a.x+u*e,n,a.z+d*e);let i=s(this.desired.x,this.desired.z);this.desired.y<i+(t?1.8:1.3)&&(this.desired.y=i+(t?1.8:1.3)),this.camera.position.lerp(this.desired,1-Math.exp(-r*4));let o=t?a.h+Math.sin(a.pitch)*6.5+1.4:a.h+.4;this.camera.lookAt(a.x-u*(6+Math.max(0,this.orbitLift)*.45),o,a.z-d*(6+Math.max(0,this.orbitLift)*.45))}this.dome&&this.dome.position.copy(this.camera.position),this.sun.position.set(a.x+this.sunDir.x*80,this.sunDir.y*90+20,a.z+this.sunDir.z*80),this.sun.target.position.set(a.x,a.h,a.z),this.sun.target.updateMatrixWorld()}render(){this.renderer.render(this.scene,this.camera),this.renderEye()}attachEye(e){this.eyeRenderer?.dispose(),this.eyeRenderer=new Rd({canvas:e,antialias:!0,alpha:!1,preserveDrawingBuffer:!0}),this.eyeRenderer.outputColorSpace=He,this.eyeRenderer.toneMapping=this.eyeV3?6:4,this.eyeRenderer.shadowMap.enabled=this.eyeV3||this.eyeShadows,this.eyeRenderer.setPixelRatio(Math.min(2,window.devicePixelRatio||1))}renderEye(){let e=this.eyeRenderer,t=this.eyeFocus,n=this.world;if(!e||!t||!n)return;let r=e.domElement,i=r.clientWidth,a=r.clientHeight;if(i<4||a<4)return;(r.width!==Math.floor(i*e.getPixelRatio())||r.height!==Math.floor(a*e.getPixelRatio()))&&e.setSize(i,a,!1),e.toneMappingExposure=this.renderer.toneMappingExposure;let o=Cp(t.yaw);if(this.eyeCam.aspect=i/a,n.id===`hillclimb`){let e=Math.cos(t.pitch),n=Math.sin(t.pitch);this.eyeCam.position.set(t.x+o.fx*(1.05*e-1.45*n),t.h+1.05*n+1.45*e,t.z+o.fz*(1.05*e-1.45*n)),this.eyeCam.up.set(-o.fx*n,e,-o.fz*n),this.eyeCam.lookAt(t.x+o.fx*(40*e-.85*n),t.h+40*n+.85*e,t.z+o.fz*(40*e-.85*n))}else this.eyeCam.position.set(t.x+o.fx*1.05,t.h+1.45,t.z+o.fz*1.05),this.eyeCam.up.set(0,1,0),this.eyeCam.lookAt(t.x+o.fx*40,t.h+.85-t.pitch*10,t.z+o.fz*40);this.eyeCam.updateProjectionMatrix(),this.dome&&this.dome.position.copy(this.eyeCam.position),e.render(this.scene,this.eyeCam),this.dome&&this.dome.position.copy(this.camera.position)}captureEye(){let e=this.eyeRenderer?.domElement;if(!e||e.width<8||e.height<8)return null;try{return e.toDataURL(`image/jpeg`,.72)}catch{return null}}dispose(){this.clearStage(),this.envTex?.dispose(),this.pmrem.dispose(),this.eyeRenderer?.dispose(),this.renderer.dispose()}async tex(e,n){let r=this.texCache.get(e);if(r)return r;let i=await new Rs().loadAsync(e);return i.wrapS=t,i.wrapT=t,i.colorSpace=n?He:``,i.anisotropy=8,this.texCache.set(e,i),i}applyTex(e,t,n){if(!e)return;let r=e.material;r.map=t,r.normalMap=n,r.normalScale.set(1.15,1.15),r.roughness=.94,r.color.setRGB(1,1,1),r.needsUpdate=!0}nasaLook(e){return e.id===`hellas`&&(this.marsLook===`nasa`||this.marsLook===`nasa_v2`)}woodsV2(e){return e.id===`underwood`&&(this.woodsLook===`woods_v2`||this.woodsLook===`woods_v3`)}woodsV3(e){return e.id===`underwood`&&this.woodsLook===`woods_v3`}applyRenderLook(e){let t=1024;this.sun.shadow.mapSize.x!==t&&(this.sun.shadow.mapSize.set(t,t),this.sun.shadow.map?.dispose(),this.sun.shadow.map=null),this.sun.shadow.bias=e?-2e-4:-25e-5,this.sun.shadow.normalBias=e?.025:.04,this.sun.shadow.radius=e?4:1;let n=e?6:4;this.renderer.toneMapping=n,this.eyeRenderer&&(this.eyeRenderer.toneMapping=n,this.eyeRenderer.shadowMap.enabled=e),this.eyeV3=e,this.eyeShadows=!1}async skyTex(e){let r=this.texCache.get(e);if(r)return r;let i=await new Rs().loadAsync(e);return i.wrapS=t,i.wrapT=n,i.colorSpace=``,i.generateMipmaps=!1,i.minFilter=s,i.magFilter=s,this.texCache.set(e,i),i}addSky(e,t){let[n,r]=Hh.bandEl,i=480*Math.tan((r-2)*Math.PI/180),a=480*Math.tan((n+2)*Math.PI/180),o=new Y(480,480,a-i,96,1,!0);o.translate(0,(i+a)/2,0);let s=new Xo({side:2,depthTest:!1,depthWrite:!1,transparent:!1,blending:5,blendSrc:204,blendDst:205,uniforms:{bandMap:{value:null},bandAlpha:{value:null},ready:{value:0},azOff:{value:Kh(e)},elTop:{value:n},elBot:{value:r}},vertexShader:`
        varying vec3 vDir;
        void main() {
          vDir = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,fragmentShader:`
        varying vec3 vDir;
        uniform sampler2D bandMap;
        uniform sampler2D bandAlpha;
        uniform float ready;
        uniform float elTop;
        uniform float elBot;
        ${qh}
        void main() {
          vec3 dir = normalize(vDir);
          float el = elDeg(dir);
          if (ready < 0.5 || el > elTop || el < elBot) discard;
          vec2 uv = vec2(azU(dir), (el - elBot) / (elTop - elBot));
          gl_FragColor = vec4(texture2D(bandMap, uv).rgb, texture2D(bandAlpha, uv).r);
        }
      `}),c=new q(o,s);c.frustumCulled=!1,c.renderOrder=-.5,c.name=`mars-horizon`,t.add(c);let l=t.material;Promise.all([this.skyTex(`/assets/sky/mars_sky.jpg`),this.skyTex(`/assets/sky/mars_horizon.jpg`),this.skyTex(`/assets/sky/mars_horizon_a.png`)]).then(([e,n,r])=>{this.dome===t&&(l.uniforms.skyMap.value=e,l.uniforms.useSky.value=1,s.uniforms.bandMap.value=Gh(n,r)??n,s.uniforms.bandAlpha.value=r,s.uniforms.ready.value=1,this.skyReady=!0)}).catch(e=>console.warn(`mars sky`,e))}applyNasa(e,t,n){if(!e)return;let r=e.material;if(r.map=t[0],r.normalMap=t[1],r.roughnessMap=t[2],r.roughness=1,r.normalScale.set(Hh.normalScale,Hh.normalScale),r.color.setRGB(Hh.albedoGain[0],Hh.albedoGain[1],Hh.albedoGain[2],Ue),r.envMap=this.envTex,r.envMapIntensity=Hh.envIntensity,n){let[e,t]=Hh.roadBlend;r.onBeforeCompile=r=>{r.uniforms.mapB={value:n.set[0]},r.uniforms.norB={value:n.set[1]},r.uniforms.rouB={value:n.set[2]},r.uniforms.blendLo={value:n.halfWidth+e},r.uniforms.blendHi={value:n.halfWidth+t},r.uniforms.uvk={value:n.uvk},r.vertexShader=r.vertexShader.replace(`#include <common>`,`#include <common>
attribute float aDist;
varying float vDist;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vDist = aDist;`),r.fragmentShader=r.fragmentShader.replace(`#include <common>`,`#include <common>
             uniform sampler2D mapB;
             uniform sampler2D norB;
             uniform sampler2D rouB;
             uniform float blendLo;
             uniform float blendHi;
             uniform float uvk;
             varying float vDist;`).replace(`#include <map_fragment>`,`float wB = smoothstep(blendLo, blendHi, vDist);
             diffuseColor *= mix(texture2D(map, vMapUv), texture2D(mapB, vMapUv * uvk), wB);`).replace(`#include <roughnessmap_fragment>`,`float roughnessFactor = roughness *
               mix(texture2D(roughnessMap, vRoughnessMapUv).g, texture2D(rouB, vRoughnessMapUv * uvk).g, wB);`).replace(`#include <normal_fragment_maps>`,`vec3 mapN = mix(texture2D(normalMap, vNormalMapUv).xyz, texture2D(norB, vNormalMapUv * uvk).xyz, wB) * 2.0 - 1.0;
             mapN.xy *= normalScale;
             normal = normalize(tbn * mapN);`)},r.customProgramCacheKey=()=>`mars-nasa-road`}r.needsUpdate=!0}async dressNasa(e,t){let n=e=>Promise.all([this.tex(`/assets/ground/${e}_diff.jpg`,!0),this.tex(`/assets/ground/${e}_nor.png`,!1),this.tex(`/assets/ground/${e}_rough.jpg`,!1)]),[r,i]=await Promise.all([n(Hh.terrain),n(Hh.road)]);t===this.dressGen&&this.world?.id===e.id&&(this.applyNasa(this.terrainMesh,r,null),this.applyNasa(this.roadMesh,i,{set:r,halfWidth:e.halfWidth,uvk:6/7}),this.groundReady=!0)}v2Arrays=null;layerArraysV2(){if(this.v2Arrays)return this.v2Arrays;let e=async e=>{let t=await(await fetch(e)).blob();return createImageBitmap(t,{colorSpaceConversion:`none`,premultiplyAlpha:`none`})},n=e=>{let t=document.createElement(`canvas`);t.width=e.width,t.height=e.height;let n=t.getContext(`2d`,{willReadFrequently:!0});return n.drawImage(e,0,0),n.getImageData(0,0,e.width,e.height).data};return this.v2Arrays=Promise.all([e(`/assets/ground/mars_v2_diff.jpg`),e(`/assets/ground/mars_v2_nor.png`),e(`/assets/ground/mars_v2_rough.jpg`)]).then(([e,r,i])=>{let a=e.width,o=Math.round(e.height/a),c=n(e),d=n(r),f=n(i),p=new Uint8Array(a*a*4*o),m=new Uint8Array(a*a*4*o);for(let e=0;e<o;e++)for(let t=0;t<a;t++){let n=(e*a+(a-1-t))*a*4,r=(e*a+t)*a*4;for(let e=0;e<a*4;e+=4)p[r+e]=c[n+e],p[r+e+1]=c[n+e+1],p[r+e+2]=c[n+e+2],p[r+e+3]=255,m[r+e]=d[n+e],m[r+e+1]=d[n+e+1],m[r+e+2]=d[n+e+2],m[r+e+3]=f[n+e]}let h=(e,n)=>{let r=new nn(e,a,a,o);return r.format=T,r.type=u,r.colorSpace=n?He:``,r.wrapS=t,r.wrapT=t,r.magFilter=s,r.minFilter=l,r.generateMipmaps=!0,r.anisotropy=8,r.needsUpdate=!0,r};return[h(p,!0),h(m,!1)]}),this.v2Arrays}async splatTex(e){let t=this.texCache.get(e);if(t)return t;let r=await new Rs().loadAsync(e);return r.wrapS=n,r.wrapT=n,r.colorSpace=``,r.magFilter=s,r.minFilter=s,r.generateMipmaps=!1,this.texCache.set(e,r),r}applyNasaV2(e,t,n,r){if(!e)return;let i=e.material;i.map=t[0],i.normalMap=t[1],i.roughnessMap=t[2],i.roughness=1,i.normalScale.set(Hh.normalScale,Hh.normalScale),i.color.setRGB(Hh.albedoGain[0],Hh.albedoGain[1],Hh.albedoGain[2],Ue),i.envMap=this.envTex,i.envMapIntensity=Hh.envIntensity;let[a,o]=Hh.roadBlend,s=Uh.tiles;i.onBeforeCompile=e=>{e.uniforms.splatA={value:r.a},e.uniforms.splatB={value:r.b},e.uniforms.layAlb={value:r.alb},e.uniforms.layNor={value:r.nor},e.uniforms.layTile={value:new $t(s[0],s[1],s[2],s[3])},e.uniforms.splatBox={value:new $t(r.box[0],r.box[1],r.box[2],r.box[3])},e.uniforms.macroRange={value:new B(Uh.macro[0],Uh.macro[1])},e.uniforms.roadK={value:Uh.roadK},n&&(e.uniforms.mapB={value:n.set[0]},e.uniforms.norB={value:n.set[1]},e.uniforms.rouB={value:n.set[2]},e.uniforms.blendLo={value:n.halfWidth+a},e.uniforms.blendHi={value:n.halfWidth+o},e.uniforms.uvk={value:n.uvk}),e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>\nvarying vec2 vXZ;${n?`
attribute float aDist;
varying float vDist;`:``}`).replace(`#include <begin_vertex>`,`#include <begin_vertex>\nvXZ = position.xz;${n?`
vDist = aDist;`:``}`);let t=`
        vec2 sUv = (vXZ - splatBox.xy) * splatBox.zw;
        vec4 spB = texture2D(splatB, sUv);
        vec4 sp = vec4(texture2D(splatA, sUv).rgb, spB.r);
        float sS = sp.x + sp.y + sp.z + sp.w;
        vec3 q0 = vec3(vXZ / layTile.x, 0.0);
        vec3 q1 = vec3(vXZ / layTile.y, 1.0);
        vec3 q2 = vec3(vXZ / layTile.z, 2.0);
        vec3 q3 = vec3(vXZ / layTile.w, 3.0);
        vec3 lA = sp.x * texture(layAlb, q0).rgb + sp.y * texture(layAlb, q1).rgb
                + sp.z * texture(layAlb, q2).rgb + sp.w * texture(layAlb, q3).rgb;
        vec4 lN = sp.x * texture(layNor, q0) + sp.y * texture(layNor, q1) + sp.z * texture(layNor, q2) + sp.w * texture(layNor, q3);
        float macroF = macroRange.x + (macroRange.y - macroRange.x) * spB.g;`;e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
           uniform sampler2D splatA;
           uniform sampler2D splatB;
           uniform highp sampler2DArray layAlb;
           uniform highp sampler2DArray layNor;
           uniform vec4 layTile;
           uniform vec4 splatBox;
           uniform vec2 macroRange;
           uniform float roadK;
           varying vec2 vXZ;${n?`
           uniform sampler2D mapB;
           uniform sampler2D norB;
           uniform sampler2D rouB;
           uniform float blendLo;
           uniform float blendHi;
           uniform float uvk;
           varying float vDist;`:``}`).replace(`#include <map_fragment>`,n?`${t}
               float wB = smoothstep(blendLo, blendHi, vDist);
               vec3 cR = texture2D(map, vMapUv).rgb * (1.0 - roadK * sS) + roadK * lA;
               vec3 cT = texture2D(mapB, vMapUv * uvk).rgb * (1.0 - sS) + lA;
               diffuseColor.rgb *= mix(cR, cT, wB) * macroF;`:`${t}
               diffuseColor.rgb *= (texture2D(map, vMapUv).rgb * (1.0 - sS) + lA) * macroF;`).replace(`#include <roughnessmap_fragment>`,n?`float roughnessFactor = roughness * mix(
                 texture2D(roughnessMap, vRoughnessMapUv).g * (1.0 - roadK * sS) + roadK * lN.a,
                 texture2D(rouB, vRoughnessMapUv * uvk).g * (1.0 - sS) + lN.a, wB);`:`float roughnessFactor = roughness * (texture2D(roughnessMap, vRoughnessMapUv).g * (1.0 - sS) + lN.a);`).replace(`#include <normal_fragment_maps>`,n?`vec3 nRd = texture2D(normalMap, vNormalMapUv).xyz;
               vec3 nTr = texture2D(norB, vNormalMapUv * uvk).xyz;
               vec3 mR = vec3((nRd.xy * 2.0 - 1.0) * (1.0 - 0.5 * roadK * sS) + roadK * (2.0 * lN.xy - sS),
                              (nRd.z * (1.0 - roadK * sS) + roadK * lN.z) * 2.0 - 1.0);
               vec3 mT = vec3((nTr.xy * 2.0 - 1.0) * (1.0 - sS + ${Uh.detail.toFixed(3)} * sS) + (2.0 * lN.xy - sS),
                              (nTr.z * (1.0 - sS) + lN.z) * 2.0 - 1.0);
               vec3 mapN = mix(mR, mT, wB);
               mapN.xy *= normalScale;
               normal = normalize(tbn * mapN);`:`vec3 nTr = texture2D(normalMap, vNormalMapUv).xyz;
               vec3 mapN = vec3((nTr.xy * 2.0 - 1.0) * (1.0 - sS + ${Uh.detail.toFixed(3)} * sS) + (2.0 * lN.xy - sS),
                                (nTr.z * (1.0 - sS) + lN.z) * 2.0 - 1.0);
               mapN.xy *= normalScale;
               normal = normalize(tbn * mapN);`)},i.customProgramCacheKey=()=>n?`mars-nasa-v2-road`:`mars-nasa-v2-terrain`,i.needsUpdate=!0}async dressNasaV2(e,t){let n=e=>Promise.all([this.tex(`/assets/ground/${e}_diff.jpg`,!0),this.tex(`/assets/ground/${e}_nor.png`,!1),this.tex(`/assets/ground/${e}_rough.jpg`,!1)]),[r,i,a,o,s]=await Promise.all([n(Hh.terrain),n(Hh.road),this.layerArraysV2(),this.splatTex(`/assets/ground/mars_v2_splat_a.png`),this.splatTex(`/assets/ground/mars_v2_splat_b.png`)]);if(t!==this.dressGen||this.world?.id!==e.id)return;let c=1/0,l=1/0;for(let t of e.samples)c=Math.min(c,t.x),l=Math.min(l,t.z);let u=Uh.splatRes,d=o.image,f=[c-70-.5*u,l-70-.5*u,1/(d.width*u),1/(d.height*u)],p={alb:a[0],nor:a[1],a:o,b:s,box:f};this.applyNasaV2(this.terrainMesh,r,null,p),this.applyNasaV2(this.roadMesh,i,{set:r,halfWidth:e.halfWidth,uvk:6/7},p),this.groundReady=!0}isDressed(){let e=this.world;return e?this.woodsV2(e)?this.groundReady&&!!this.woods?.ready():this.circuit?this.groundReady&&this.circuit.ready():this.space?this.space.ready():this.atmo?this.atmo.ready():this.hillclimb?!0:this.nasaLook(e)?this.groundReady&&this.skyReady:this.groundReady:!1}async dress(e){let t=++this.dressGen;if(this.groundReady=!1,this.space){try{await this.space.dress(t)}catch(e){console.warn(`space ground textures`,e)}return}if(this.hillclimb){this.groundReady=!0;return}if(this.atmo){try{await this.atmo.dress(t)}catch(e){console.warn(`atmo ground textures`,e)}return}if(this.nasaLook(e)){try{this.marsLook===`nasa_v2`?await this.dressNasaV2(e,t):await this.dressNasa(e,t)}catch(e){console.warn(`mars ground textures`,e)}return}if(this.woodsV2(e)){try{await this.woods?.dress(t)}catch(e){console.warn(`woods ground textures`,e)}return}let n=e.id===`circuit`?`grass`:e.id===`hellas`?`slabs`:`forest`,r=e.id===`circuit`?`asphalt`:n,i=n,a=r;try{let[o,s,c,l]=await Promise.all([this.tex(`/assets/ground/${n}_diff.jpg`,!0),this.tex(`/assets/ground/${i}_nor.jpg`,!1),this.tex(`/assets/ground/${r}_diff.jpg`,!0),this.tex(`/assets/ground/${a}_nor.jpg`,!1)]);if(t!==this.dressGen||this.world?.id!==e.id)return;if(this.applyTex(this.terrainMesh,o,s),this.applyTex(this.roadMesh,c,l),this.circuit)for(let e of[this.terrainMesh,this.roadMesh])e&&(e.material.roughness=.96);if(e.id===`hellas`&&(this.rust(this.terrainMesh),this.rust(this.roadMesh)),this.groundReady=!0,e.id===`underwood`){let[n,r]=await Promise.all([this.tex(`/assets/ground/mud_diff.jpg`,!0),this.tex(`/assets/ground/leaves_diff.jpg`,!0)]);if(t!==this.dressGen||this.world?.id!==e.id)return;this.mixForest(this.terrainMesh,n,r),this.mixForest(this.roadMesh,n,r)}}catch(e){console.warn(`ground textures`,e)}}rust(e){if(!e)return;let t=e.material;t.onBeforeCompile=e=>{e.fragmentShader=e.fragmentShader.replace(`#include <map_fragment>`,`#include <map_fragment>
         {
           float moss = diffuseColor.g - max(diffuseColor.r, diffuseColor.b);
           diffuseColor.rgb = mix(diffuseColor.rgb, diffuseColor.rgb * vec3(1.15, 0.62, 0.45), clamp(moss * 8.0, 0.0, 1.0));
           diffuseColor.rgb *= vec3(1.22, 0.7, 0.5);
         }`)},t.customProgramCacheKey=()=>`mars-rust`,t.needsUpdate=!0}mixForest(e,t,n){if(!e)return;let r=e.material;r.onBeforeCompile=e=>{e.uniforms.mudMap={value:t},e.uniforms.leafMap={value:n},e.vertexShader=e.vertexShader.replace(`#include <common>`,`#include <common>
attribute float aMud;
varying float vMud;`).replace(`#include <begin_vertex>`,`#include <begin_vertex>
vMud = aMud;`),e.fragmentShader=e.fragmentShader.replace(`#include <common>`,`#include <common>
uniform sampler2D mudMap;
uniform sampler2D leafMap;
varying float vMud;`).replace(`#include <map_fragment>`,`#include <map_fragment>
           {
             vec3 mudC = texture2D(mudMap, vMapUv * 0.7).rgb;
             vec3 leafC = texture2D(leafMap, vMapUv * 1.4).rgb;
             float n = fract(sin(dot(floor(vMapUv * 5.0), vec2(12.9898, 78.233))) * 43758.5453);
             diffuseColor.rgb = mix(diffuseColor.rgb, leafC, smoothstep(0.2, 0.85, n) * (1.0 - vMud) * 0.75);
             diffuseColor.rgb = mix(diffuseColor.rgb, mudC, clamp(vMud, 0.0, 1.0));
           }`)},r.customProgramCacheKey=()=>`forest-mix`,r.needsUpdate=!0}remember(e){e.traverse(e=>{let t=e;if(!t.isMesh)return;this.keepGeo.add(t.geometry);let n=Array.isArray(t.material)?t.material:[t.material];for(let e of n)this.keepMat.add(e)})}baked(e){e.updateWorldMatrix(!0,!1);let t=e.geometry.clone();t.applyMatrix4(e.matrixWorld),t.computeBoundingBox();let n=t.boundingBox,r=new V,i=new V;n.getSize(r),n.getCenter(i);let a=1/Math.max(r.x,r.y,r.z,1e-4);return t.translate(-i.x,-n.min.y,-i.z),t.scale(a,a,a),this.keepGeo.add(t),t}vehicleKind(e){return e.id===`moon`?`lrv`:e.id===`europa`?`europa_rover`:e.id===`titan`?`titan_rover`:e.id===`venus`?`venus_rover`:e.id===`hellas`?`rover`:e.id===`underwood`||e.id===`hillclimb`?`truck`:`race`}mountCars(e){if(this.space&&this.space.world===e){this.space.mountCars();return}if(this.atmo&&this.atmo.world===e){this.atmo.mountCars();return}let t=this.vehicleKind(e),n=this.vehicleTemplates.get(t),r=t===`truck`?`suv`:t,i=[...Jf.map(e=>({id:e.id,paint:e.paint}))];if(e.id===`hellas`)for(let[e,t]of this.extraCars)i.push({id:e,paint:t});for(let e of i){let i=this.cars.get(e.id);i&&this.stage.remove(i.group);let a=t===`race`&&this.raceLook===`f1_v1`?Pm(e.paint,this.circuitLook===`circuit_v2`):t===`truck`&&this.suvLook===`suv_v4`&&this.vehicleTemplates.has(`suv_v4`)?Cm(this.vehicleTemplates.get(`suv_v4`),e.paint,this.woodsLook===`woods_v3`,this.suvV4Tex):t===`truck`&&(this.suvLook===`suv_v2`||this.suvLook===`suv_v3`)?vm(e.paint,this.suvLook===`suv_v3`):n?this.fromTemplate(n,e.paint,t===`rover`?.12:.62):Yh(e.paint,r);this.circuit&&t===`race`&&this.circuit.addContact(a.group),this.stage.add(a.group),a.group.visible=!1,this.cars.set(e.id,a),this.spin.has(e.id)||this.spin.set(e.id,0)}}ensureCars(e){let t=e.some(e=>!this.extraCars.has(e.id));for(let t of e)this.extraCars.set(t.id,t.paint);t&&this.world&&this.ready&&this.mountCars(this.world)}setHidden(e){this.hidden=new Set(e),this.updateCarVisibility()}updateCarVisibility(){for(let[e,t]of this.cars)t.group.visible=this.syncedCars.has(e)&&this.placedCars.has(t.group)&&!this.hidden.has(e)}project(e,t,n){let r=new V(e,t,n).project(this.camera),i=this.renderer.domElement,a=i.clientWidth||1280,o=i.clientHeight||720;return{x:(r.x*.5+.5)*a,y:(-r.y*.5+.5)*o,ok:r.z>-1&&r.z<1}}splitPackedWheels(e){let t=[];e.traverse(e=>{let n=e;n.isMesh&&!/wheel/i.test(n.name)&&t.push(n)});for(let e of t){let t=(Array.isArray(e.material)?e.material:[e.material]).findIndex(e=>/wheel/i.test(e.name??``));t>=0&&this.carveWheels(e,t)}}carveWheels(e,t){let n=e.geometry,r=n.getIndex(),i=n.getAttribute(`position`);if(!r||!i||!e.parent)return;let a=n.groups.length?n.groups.slice():[{start:0,count:r.count,materialIndex:0}],o=a.find(e=>e.materialIndex===t);if(!o)return;let s=Math.floor(o.count/3),c=[];for(let e=0;e<s;e++){let t=o.start+e*3,n=r.getX(t),a=r.getX(t+1),s=r.getX(t+2);c.push({t:e,x:(i.getX(n)+i.getX(a)+i.getX(s))/3,y:(i.getY(n)+i.getY(a)+i.getY(s))/3,z:(i.getZ(n)+i.getZ(a)+i.getZ(s))/3})}let l=[];for(let e of c){let t=null;for(let n of l){let r=e.x-n.x,i=e.y-n.y,a=e.z-n.z;if(r*r+i*i+a*a<.2025){t=n;break}}if(!t)l.push({x:e.x,y:e.y,z:e.z,n:1});else{let n=t.n+1;t.x=(t.x*t.n+e.x)/n,t.y=(t.y*t.n+e.y)/n,t.z=(t.z*t.n+e.z)/n,t.n=n}}let u=l.filter(e=>e.n>80);if(u.length<2)return;let d=c.map(e=>{let t=0,n=1/0;for(let r=0;r<u.length;r++){let i=u[r],a=(e.x-i.x)**2+(e.y-i.y)**2+(e.z-i.z)**2;a<n&&(n=a,t=r)}return t}),f=(Array.isArray(e.material)?e.material:[e.material])[t];f instanceof X&&(f.metalness=.35,f.roughness=.62);let p=[`position`,`normal`,`uv`];for(let t=0;t<u.length;t++){let i=c.filter((e,n)=>d[n]===t),a=i.length*3;if(!a)continue;let s=new Lr;for(let e of p){let t=n.getAttribute(e);if(!t)continue;let c=new Float32Array(a*t.itemSize),l=0;for(let e of i){let n=o.start+e.t*3;for(let e=0;e<3;e++){let i=r.getX(n+e);for(let e=0;e<t.itemSize;e++)c[l++]=t.getComponent(i,e)}}s.setAttribute(e,new G(c,t.itemSize))}s.computeBoundingBox();let l=s.boundingBox.getCenter(new V);s.translate(-l.x,-l.y,-l.z);let u=new q(s,f);u.name=`wheel`,u.castShadow=!0,l.applyMatrix4(e.matrix),u.position.copy(l),u.quaternion.copy(e.quaternion),u.scale.copy(e.scale),e.parent.add(u),this.keepGeo.add(s)}let m=[];n.clearGroups();for(let e of a){if(e.materialIndex===t)continue;let i=m.length;for(let t=0;t<e.count;t++)m.push(r.getX(e.start+t));n.addGroup(i,e.count,e.materialIndex)}n.setIndex(m)}prepareVehicle(e,t){e.rotation.y=Math.PI,e.updateMatrixWorld(!0);let n=new tr().setFromObject(e),r=n.getSize(new V),i=n.getCenter(new V),a=t/Math.max(r.x,r.z,.01),o=new U;e.scale.setScalar(a),e.position.set(-i.x*a,-n.min.y*a,-i.z*a),o.add(e),o.updateMatrixWorld(!0),this.splitPackedWheels(e);let s=[];e.traverse(e=>{e.isMesh&&/wheel/i.test(e.name)&&s.push(e)});for(let e of s){let t=new V,n=new V;e.getWorldPosition(t),e.getWorldScale(n),o.worldToLocal(t);let r=new U;r.name=e.name,r.position.copy(t),e.parent?.remove(e),e.position.set(0,0,0),e.rotation.set(0,0,0),e.scale.copy(n),r.add(e),o.add(r)}return o.traverse(e=>{let t=e;t.isMesh&&this.keepGeo.add(t.geometry)}),o}fromTemplate(e,t,n=.62){let r=e.clone(!0),i=new W(t);r.traverse(e=>{let t=e;if(!t.isMesh||/wheel/i.test(t.name))return;let r=(Array.isArray(t.material)?t.material:[t.material]).map(e=>{let t=e.clone();return t instanceof X&&t.color.lerp(i,n),t});t.material=r.length===1?r[0]:r});let a=[],o=[];return r.traverse(e=>{let t=e;t.isMesh&&/wheel/i.test(t.name)&&a.push(t),e.type===`Group`&&/front/i.test(e.name)&&o.push(e)}),{group:r,wheels:a,steered:o,lampMat:new X({color:2757136,emissive:0}),brakeMats:[]}}preloadAssets(){let e=new Kd,t=e=>t=>{console.error(e,t),window.__assetError=e+` `+String(t)};e.loadAsync(`/assets/scenery/moon_rock_01/moon_rock_01_1k.gltf`).then(e=>{let t=e.scene.getObjectByName(`moon_rock_01_LOD2`);t?.isMesh&&(this.remember(e.scene),this.rockGeo=this.baked(t),this.rockMat=t.material,this.applyLibrary())}).catch(t(`rock`)),e.loadAsync(`/assets/scenery/shrub_02/shrub_02_1k.gltf`).then(e=>{let t=e.scene.getObjectByName(`shrub_02_a`);t?.isMesh&&(this.remember(e.scene),this.shrubGeo=this.baked(t),this.shrubMat=t.material,this.applyLibrary())}).catch(t(`shrub`)),e.loadAsync(`/assets/scenery/fern_02/fern_02_1k.gltf`).then(e=>{let t=e.scene.getObjectByName(`fern_02_a`);t?.isMesh&&(this.remember(e.scene),this.fernGeo=this.baked(t),this.fernMat=t.material,this.applyLibrary())}).catch(t(`fern`));for(let[n,r,i]of[[`/assets/scenery/rock_face_01/rock_face_01_1k.gltf`,`rock_face_01`,`hill`],[`/assets/scenery/rock_07/rock_07_1k.gltf`,`rock_07`,`pebble`],[`/assets/scenery/shrub_03/shrub_03_1k.gltf`,`shrub_03_a`,`bush`]])e.loadAsync(n).then(e=>{let t=e.scene.getObjectByName(r);if(!t?.isMesh)return;this.remember(e.scene);let n=this.baked(t),a=t.material;i===`hill`?(this.hillGeo=n,this.hillMat=a):i===`pebble`?(this.pebbleGeo=n,this.pebbleMat=a):(this.bushGeo=n,this.bushMat=a),this.applyLibrary()}).catch(t(i));let n=[[`rover`,`/assets/cars/curiosity.glb`,3.1],[`truck`,`/assets/cars/truck.glb`,4.4],[`race`,`/assets/cars/race.glb`,4.6]];this.suvLook===`suv_v4`&&Promise.all([e.loadAsync(ym),xm()]).then(([e,t])=>{this.suvV4Tex=t,this.vehicleTemplates.set(`suv_v4`,e.scene),this.world&&this.vehicleKind(this.world)===`truck`&&this.mountCars(this.world)}).catch(t(`suv_v4`));for(let[r,i,a]of n)e.loadAsync(i).then(e=>{this.vehicleTemplates.set(r,this.prepareVehicle(e.scene,a)),this.world&&this.vehicleKind(this.world)===r&&this.mountCars(this.world)}).catch(t(r))}addHills(e){let t=this.pebbleGeo,n=this.pebbleMat;if(!t||!n)return;let r=0,i=0;for(let t of e.samples)r+=t.x,i+=t.z;r/=e.samples.length,i/=e.samples.length;let a=0;for(let t of e.samples)a=Math.max(a,Math.hypot(t.x-r,t.z-i));let o=Jh(3),s=[];for(let t=0;t<7;t++){let n=12+o()*10,c=a+e.halfWidth+18+n*.65,l=t/7*Math.PI*2+o()*.3,u=r+Math.cos(l)*c,d=i+Math.sin(l)*c,f=Q(e,u,d);for(let e=0;e<4;e++){let t=o()*Math.PI*2,r=e===0?0:n*(.22+o()*.2);s.push({x:u+Math.cos(t)*r,z:d+Math.sin(t)*r,y:f-n*.32,s:n*(e===0?1:.62+o()*.28),ry:o()*6,flat:.8+o()*.35,wide:.85+o()*.4,deep:.85+o()*.4})}}this.scatter(`photo-hill`,t,n,s)}scatter(e,t,n,r){if(!r.length)return;let i=new Ii(t,n,r.length);i.name=e,i.castShadow=!0,i.receiveShadow=!0;let a=new jn,o=new W;r.forEach((e,t)=>{a.position.set(e.x,e.y,e.z),a.rotation.set(0,e.ry,0),a.scale.set(e.s*(e.wide??1),e.s*(e.flat??1),e.s*(e.deep??1)),a.updateMatrix(),i.setMatrixAt(t,a.matrix),o.setHex(e.tint??16777215),i.setColorAt(t,o)}),i.instanceMatrix.needsUpdate=!0,i.instanceColor&&(i.instanceColor.needsUpdate=!0),this.stage.add(i)}applyLibrary(){let e=this.world;if(!e)return;if(this.atmo){this.atmo.addRocks();return}if(this.space){this.space.addRocks(),window.__assets={rock:!!this.rockGeo,shrub:!!this.shrubGeo,fern:!!this.fernGeo,world:e.id};return}let t=[];this.rockGeo&&this.stage.traverse(e=>{(e.name===`stand-stone`||e.name===`photo-stone`||e.name===`photo-hill`)&&t.push(e)}),this.hillGeo&&this.stage.traverse(e=>{e.name===`photo-hill`&&t.push(e)}),(this.shrubGeo||this.bushGeo)&&e.trees&&this.stage.traverse(e=>{(e.name===`photo-plant`||e.name===`photo-bush`)&&t.push(e)});for(let e of t){e.parent?.remove(e);let t=e;t.geometry&&!this.keepGeo.has(t.geometry)&&t.geometry.dispose?.()}e.id===`hellas`&&this.addHills(e);let n=e.id===`underwood`&&this.pebbleGeo?this.pebbleGeo:this.rockGeo,r=e.id===`underwood`&&this.pebbleMat?this.pebbleMat:this.rockMat;if(n&&r){let t=e.hazards.filter(e=>e.kind===`stone`).map(t=>({x:t.x,y:Q(e,t.x,t.z),z:t.z,s:e.id===`underwood`?t.radius*2.4:t.radius*2,flat:e.id===`underwood`?.85:.65,ry:t.x*.7}));if(e.id===`hellas`&&this.pebbleGeo&&this.pebbleMat){let t=Jh(19),n=[];for(let r=0;r<80;r++){let r=e.samples[Math.floor(t()*e.samples.length)],i=(t()<.5?-1:1)*(e.halfWidth+2+t()*22),a=r.x+r.lx*i+r.tx*(t()-.5)*4,o=r.z+r.lz*i+r.tz*(t()-.5)*4;if(mp(e,a,o).dist<e.halfWidth+1.6)continue;let s=.7+t()*1.8;n.push({x:a,y:Q(e,a,o)-s*.3,z:o,s,ry:t()*6,flat:.75+t()*.4,wide:.85+t()*.4,deep:.85+t()*.4})}this.scatter(`photo-stone`,this.pebbleGeo,this.pebbleMat,n)}this.scatter(`photo-stone`,n,r,t)}if(this.woodsV2(e))this.woods?.addPlants();else if(e.trees&&(this.bushGeo&&this.bushMat||this.shrubGeo&&this.shrubMat)){let t=this.bushGeo??this.shrubGeo,n=this.bushMat??this.shrubMat,r=Jh(5),i=[];for(let t of e.hazards)t.kind===`bush`&&i.push({x:t.x,y:Q(e,t.x,t.z),z:t.z,s:.85+t.x%.3,ry:t.z});for(let t=0;t<500&&i.length<80;t++){let t=e.samples[Math.floor(r()*e.samples.length)],n=(r()<.5?-1:1)*(e.halfWidth+1.5+r()*8),a=t.x+t.lx*n,o=t.z+t.lz*n;mp(e,a,o).dist<e.halfWidth+1.3||i.push({x:a,y:Q(e,a,o),z:o,s:.7+r()*.7,ry:r()*6})}if(this.scatter(`photo-bush`,t,n,i),this.fernGeo&&this.fernMat){let t=[];for(let n=0;n<400&&t.length<40;n++){let n=e.samples[Math.floor(r()*e.samples.length)],i=(r()<.5?-1:1)*(e.halfWidth+1.1+r()*5),a=n.x+n.lx*i,o=n.z+n.lz*i;mp(e,a,o).dist<e.halfWidth+.8||t.push({x:a,y:Q(e,a,o),z:o,s:.55+r()*.45,ry:r()*6})}this.scatter(`photo-plant`,this.fernGeo,this.fernMat,t)}}window.__assets={rock:!!this.rockGeo,shrub:!!this.shrubGeo,fern:!!this.fernGeo,world:e.id}}clearStage(){let e=[];this.stage.traverse(t=>e.push(t));for(let t of e){let e=t,n=e.material,r=e=>{this.keepMat.has(e)||e.dispose()};e.geometry&&!this.keepGeo.has(e.geometry)&&e.geometry.dispose?.(),Array.isArray(n)?n.forEach(r):n&&r(n)}if(this.stage.clear(),this.dome){for(let e of this.dome.children){let t=e;t.geometry?.dispose(),t.material?.dispose()}this.dome.geometry.dispose(),this.dome.material.dispose(),this.scene.remove(this.dome),this.dome=null}this.skyReady=!1}};function $h(){return{jepa:[],vla:[],safety:[],apex:[],djepa:[],ipad:[],sgdrive:[]}}function eg(e){let t=cp(e);return{world:t,cars:wp(t),time:0,trace:null,traceNote:null,log:$h()}}var tg=document.getElementById(`c`),ng=document.getElementById(`eye`),rg=new Qh(tg);rg.attachEye(ng);var ig=rg,ag=new URLSearchParams(location.search).get(`world`)??`underwood`,og=ag===`moon`||ag===`europa`||ag===`titan`||ag===`venus`||ag===`hillclimb`,sg=eg(ag);rg.setWorld(sg.world);var cg=Jf[0].id,lg=Jf.map(e=>e.id).filter(e=>e!==cg);async function ug(e=18e4){let t=performance.now();for(;performance.now()-t<e;){let e=window.__assets;if(og?rg.isDressed()&&e?.rock:rg.isDressed()&&e?.rock&&e.shrub&&e.fern&&ig.bushGeo&&ig.pebbleGeo&&ig.vehicleTemplates.has(`truck`)&&(ig.suvLook!==`suv_v4`||ig.vehicleTemplates.has(`suv_v4`)))return await new Promise(e=>setTimeout(e,500)),!0;await new Promise(e=>setTimeout(e,200))}return!1}function dg(){let e=ig.eyeRenderer.getContext(),t=e.getExtension(`WEBGL_debug_renderer_info`);return{world:ag,look:ig.woodsLook,suv:ig.suvLook,gl:t?e.getParameter(t.UNMASKED_RENDERER_WEBGL):e.getParameter(e.RENDERER)}}var fg=new Qs(62,16/9,.15,800),pg=new H,mg=null;function hg(){mg=[];let e=new Map;ig.scene.traverse(t=>{t.isInstancedMesh&&e.set(t.geometry,(e.get(t.geometry)??0)+1)}),ig.scene.updateMatrixWorld(!0),ig.scene.traverse(t=>{let n=t;if(!n.isInstancedMesh||n.count<8)return;let r=n.geometry,i=Object.values(r.attributes).filter(e=>e.isInstancedBufferAttribute);if(i.length&&(e.get(r)??0)>1||i.some(e=>e.isInterleavedBufferAttribute||e.meshPerAttribute!==1))return;let a=r.attributes.position,o=new kr;new tr().setFromBufferAttribute(a).getCenter(o.center);let s=new V;for(let e=0;e<a.count;e++)o.radius=Math.max(o.radius,s.fromBufferAttribute(a,e).distanceTo(o.center));let c=n.count,l=new Float32Array(c*4),u=new H,d=new V;for(let e=0;e<c;e++)n.getMatrixAt(e,u),u.premultiply(n.matrixWorld),d.copy(o.center).applyMatrix4(u),l.set([d.x,d.y,d.z,o.radius*u.getMaxScaleOnAxis()*1.001+.001],e*4);let f=[n.instanceMatrix,...n.instanceColor?[n.instanceColor]:[],...i];mg.push({mesh:n,n:c,c:l,attrs:f.map(e=>({a:e,src:e.array.slice()}))})})}var gg=new Bi,_g=new kr,vg=new V,yg=10;function bg(e){mg||hg(),gg.setFromProjectionMatrix(pg.multiplyMatrices(e.projectionMatrix,e.matrixWorldInverse));let t=ig.woodsLook===`woods_v3`||!!ig.eyeShadows,n=0;t&&(vg.copy(ig.sun.position).sub(ig.sun.target.position).normalize(),n=Math.min(150,50*Math.sqrt(Math.max(0,1-vg.y*vg.y))/Math.max(vg.y,.3)+5));for(let e of mg){let r=0;for(let i=0;i<e.n;i++){let a=e.c[i*4],o=e.c[i*4+1],s=e.c[i*4+2],c=e.c[i*4+3];_g.center.set(a,o,s),_g.radius=c;let l=gg.intersectsSphere(_g);for(let e=1;t&&!l&&e<=yg;e++){let t=n*e/yg;_g.center.set(a-vg.x*t,o-vg.y*t,s-vg.z*t),_g.radius=c+n/yg*.6,l=gg.intersectsSphere(_g)}if(l){for(let{a:t,src:n}of e.attrs){let e=t.itemSize;t.array.set(n.subarray(i*e,i*e+e),r*e)}r++}}for(let{a:t}of e.attrs)t.needsUpdate=!0;e.mesh.count=r,e.mesh.frustumCulled=!1}}var xg=new URLSearchParams(location.search).get(`cull`)!==`0`;function Sg(e){let t={id:cg,...e.car},n=ig.eyeRenderer;n.setPixelRatio(1);let r=[];for(let i of e.cams){if(rg.setHidden(i.mode===`eye`?lg:[cg,...lg]),rg.sync([t],cg,`chase`,.05,e.time),(n.domElement.width!==i.w||n.domElement.height!==i.h)&&n.setSize(i.w,i.h,!1),n.toneMappingExposure=ig.renderer.toneMappingExposure,i.mode===`eye`){let e=Cp(t.yaw);if(ag===`hillclimb`){let n=Math.cos(t.pitch),r=Math.sin(t.pitch);fg.position.set(t.x+e.fx*(1.05*n-1.45*r),t.h+1.05*r+1.45*n,t.z+e.fz*(1.05*n-1.45*r)),fg.up.set(-e.fx*r,n,-e.fz*r),fg.lookAt(t.x+e.fx*(40*n-.85*r),t.h+40*r+.85*n,t.z+e.fz*(40*n-.85*r))}else fg.position.set(t.x+e.fx*1.05,t.h+1.45,t.z+e.fz*1.05),fg.up.set(0,1,0),fg.lookAt(t.x+e.fx*40,t.h+.85-t.pitch*10,t.z+e.fz*40)}else{let[e,t,n,r]=[i.origin,i.cf,i.cl,i.up],a=new V(-n[0],-n[1],-n[2]),o=new V(r[0],r[1],r[2]),s=new V(-t[0],-t[1],-t[2]);fg.position.set(e[0],e[1],e[2]),fg.quaternion.setFromRotationMatrix(pg.makeBasis(a,o,s))}fg.updateMatrixWorld(),fg.far=ig.eyeCam.far;let a=fg.near;fg.projectionMatrix.makePerspective(-i.cx*a/i.fx,(i.w-i.cx)*a/i.fx,i.cy*a/i.fy,-(i.h-i.cy)*a/i.fy,a,fg.far),fg.projectionMatrixInverse.copy(fg.projectionMatrix).invert(),ig.dome&&ig.dome.position.copy(fg.position),fg.matrixWorldInverse.copy(fg.matrixWorld).invert(),xg&&bg(fg),n.render(ig.scene,fg),r.push(n.domElement.toDataURL(`image/png`))}return r}function Cg(){let e=ig.eyeRenderer.info.render;return{calls:e.calls,triangles:e.triangles}}Object.assign(window,{rangeCam:{ready:ug,info:dg,frame:Sg,stats:Cg}});