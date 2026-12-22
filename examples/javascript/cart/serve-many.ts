// Serves 8 carts at one address, until Ctrl-C.
import { serve } from 'rlmesh';
import { cart } from './cart.ts';

const server = await serve(cart, '127.0.0.1:5555/cart', { numEnvs: 8 });
console.log(`serving 8 carts at ${server.address}`);
