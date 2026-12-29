// Author the new tables separately so large historical tabs can be retained verbatim.
import {createRequire} from 'node:module';
import {pathToFileURL} from 'node:url';
import path from 'node:path';

const [modules, output] = process.argv.slice(2);
const require = createRequire(path.join(modules, 'catalogue-builder.cjs'));
const {Workbook, SpreadsheetFile} = await import(pathToFileURL(require.resolve('@oai/artifact-tool')).href);
const chunks = [];
for await (const data of process.stdin) chunks.push(data);
const specs = JSON.parse(Buffer.concat(chunks).toString('utf8'));
const book = Workbook.create();
for (const [name, {grid, widths}] of Object.entries(specs)) {
  const sheet = book.worksheets.add(name);
  sheet.showGridLines = false;
  const block = sheet.getRangeByIndexes(0, 0, grid.length, widths.length);
  block.values = grid;
  block.format.font = {name: 'Carlito', size: 11};
  block.format.wrapText = true;
  block.format.verticalAlignment = 'center';
  widths.forEach((width, j) => {
    sheet.getRangeByIndexes(0, j, grid.length, 1).format.columnWidth = width;
  });
  const head = sheet.getRangeByIndexes(0, 0, 1, widths.length);
  head.format.fill = '#144F63';
  head.format.font = {name:'Carlito', size:11, bold:true, color:'#FFFFFF'};
  head.format.rowHeight = 32;
  sheet.freezePanes.freezeRows(1);
}
book.recalculate();
// A truncated inspection preview can omit valid tabs. Check the actual collection.
for (const name of Object.keys(specs)) {
  if (book.worksheets.getItem(name)?.name !== name) throw new Error('Missing sheet ' + name);
}
const result = await SpreadsheetFile.exportXlsx(book);
await result.save(output);
