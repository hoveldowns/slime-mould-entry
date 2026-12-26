# Beat the slime mould: entry

Practice score: 81.9, real railway beaten in 5 of 5 cities.

How it works: It grows a slime-mould network, then adds links until few single breaks strand a peak and trips are direct enough. It adds short spurs to crowded areas until 75% of people are near track, then trims every link it can spare.

Change that saved the most track: fixing two bugs, so new links close real loops instead of ending at stray points, and trimming never leaves loose track behind.

Where it will fail: cities whose real railway is small, where we build more than needed, and cities whose real railway already reaches over 75% of people.

The starting network is grown with the kit's `blob.py`: https://github.com/LordSecretive/beat-the-slime-mould
