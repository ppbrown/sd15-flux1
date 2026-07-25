# sd15-flux1_vae


( forked from my earlier sd15_vae-f8c32 repo)[


"normal" sd and sdxl vae, can be described as "f8c4":
8x scale, 4 channel.
Some later vaes like flux1 are 16 channel.

What happens if we put a 16 channel vae on sd1.5? Let's find out!

This experiment should go through multiple steps.

Step 1: Modify the sd1.5 model, so it has 16 channels instead
of just 4. 


Step 2: give a light randomness to the new channels

Step 3: Swap in use of flux1 vae from
  black-forest-labs/FLUX.1-schnell/vae
  (An open source model!!)

Step 4: test result, with

    test_merge.py


# Training it properly


TBD !
