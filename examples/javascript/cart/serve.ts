// Serves the cart, to models in any language, until Ctrl-C.
import { serve } from "rlmesh";
import { cart } from "./cart.ts";

await serve(cart, "127.0.0.1:5555/cart");
console.log("serving the cart at 127.0.0.1:5555/cart");
