function save_figure(fig_handle, output_file)
%SAVE_FIGURE Export a MATLAB figure as a high-resolution PNG file.

if nargin ~= 2
    error('save_figure:InvalidInput', ...
        'Expected a figure handle and an output filename.');
end

if ~isgraphics(fig_handle, 'figure')
    error('save_figure:InvalidFigure', 'The first input must be a figure handle.');
end

output_file = char(output_file);
[output_folder, ~, extension] = fileparts(output_file);

if isempty(extension)
    output_file = [output_file, '.png'];
elseif ~strcmpi(extension, '.png')
    error('save_figure:InvalidExtension', ...
        'Figures in this repository are exported as PNG files.');
end

if ~isempty(output_folder) && ~exist(output_folder, 'dir')
    mkdir(output_folder);
end

set(fig_handle, 'Color', 'w');
drawnow;
exportgraphics(fig_handle, output_file, 'Resolution', 300);

end
