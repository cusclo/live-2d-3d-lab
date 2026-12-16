// An optional, synthesized music box. No network, autoplay or recorded audio.
export function musicBox(){
  let ctx,timer,beat=0;
  const notes=[74,81,85,88,86,81,78,null,71,78,81,85,83,78,76,null,67,74,78,81,83,78,76,74,69,76,81,83,85,81,76,null];
  function bell(note,at,volume){
    const gain=ctx.createGain();
    gain.gain.setValueAtTime(0,at);
    gain.gain.linearRampToValueAtTime(volume,at+.026);
    gain.gain.exponentialRampToValueAtTime(.00001,at+3);
    gain.connect(ctx.destination);
    for(const h of [1,2.006]){
      const oscillator=ctx.createOscillator();
      oscillator.frequency.value=440*Math.pow(2,(note-69)/12)*h;
      const tilt=ctx.createGain();
      tilt.gain.value=h===1?1:.135;
      oscillator.connect(tilt).connect(gain);
      oscillator.start(at);oscillator.stop(at+3.1);
    }
  }
  function step(){
    const note=notes[beat%notes.length];
    if(note) bell(note,ctx.currentTime,.036);
    if(beat%8===0)bell(note-12,ctx.currentTime,.026);
    beat++;
  }
  return {
    async set(enabled){
      clearInterval(timer);
      if(enabled){
        ctx??=new AudioContext();
        await ctx.resume();
        step();timer=setInterval(step,568);
      }else await ctx?.suspend();
    },
    chime(){
      if(ctx?.state==='running')[86,90,93,97].forEach((n,i)=>bell(n,ctx.currentTime+.12*i,.026));
    }
  };
}
