import {defineConfig} from 'vite';
export default defineConfig({
  build:{rollupOptions:{output:{manualChunks(id){
    if(id.includes('node_modules/@devin/ds-kit'))return 'design-kit';
    if(id.includes('node_modules/react'))return 'react';
  }}}},
});
