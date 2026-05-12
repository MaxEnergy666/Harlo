import os
import glob
import argparse
from openpyxl import load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from copy import copy

def copy_alignment(alignment):
    """复制Alignment对象"""
    if alignment is None:
        return Alignment()
    try:
        return Alignment(
            horizontal=getattr(alignment, 'horizontal', None),
            vertical=getattr(alignment, 'vertical', None),
            textRotation=getattr(alignment, 'textRotation', None),
            wrapText=getattr(alignment, 'wrapText', None),
            shrinkToFit=getattr(alignment, 'shrinkToFit', None),
            indent=getattr(alignment, 'indent', None),
            relativeIndent=getattr(alignment, 'relativeIndent', None),
            justifyLastLine=getattr(alignment, 'justifyLastLine', None),
            readingOrder=getattr(alignment, 'readingOrder', None),
            text_rotation=getattr(alignment, 'text_rotation', None),
            wrap_text=getattr(alignment, 'wrap_text', None),
            shrink_to_fit=getattr(alignment, 'shrink_to_fit', None)
        )
    except Exception:
        # 如果复制失败，返回默认对齐方式
        return Alignment(horizontal='center', vertical='center')

def copy_font(font):
    """复制Font对象"""
    if font is None:
        return Font()
    try:
        return Font(
            name=getattr(font, 'name', None),
            size=getattr(font, 'size', None),
            bold=getattr(font, 'bold', None),
            italic=getattr(font, 'italic', None),
            vertAlign=getattr(font, 'vertAlign', None),
            underline=getattr(font, 'underline', None),
            strike=getattr(font, 'strike', None),
            color=copy(font.color) if hasattr(font, 'color') and font.color else None,
            scheme=getattr(font, 'scheme', None),
            family=getattr(font, 'family', None),
            charset=getattr(font, 'charset', None),
            condense=getattr(font, 'condense', None),
            extend=getattr(font, 'extend', None),
            outline=getattr(font, 'outline', None),
            shadow=getattr(font, 'shadow', None)
        )
    except Exception:
        # 如果复制失败，返回默认字体
        return Font()

def copy_fill(fill):
    """复制PatternFill对象"""
    if fill is None:
        return PatternFill()
    try:
        fill_type = getattr(fill, 'fill_type', None)
        if fill_type:
            return PatternFill(
                fill_type=fill_type,
                start_color=getattr(fill, 'start_color', None),
                end_color=getattr(fill, 'end_color', None),
                patternType=getattr(fill, 'patternType', None),
                fgColor=copy(fill.fgColor) if hasattr(fill, 'fgColor') and fill.fgColor else None,
                bgColor=copy(fill.bgColor) if hasattr(fill, 'bgColor') and fill.bgColor else None
            )
        return PatternFill()
    except Exception:
        # 如果复制失败，返回默认填充
        return PatternFill()

def format_excel_files_with_template(template_path: str, target_path: str):
    """
    使用模板Excel文件的格式设置来批量调整指定文件夹或单个Excel文件
    
    Args:
        template_path: 已调整好的模板Excel文件路径
        target_path: 需要调整格式的Excel文件路径（可以是单个文件或文件夹）
    """
    # 检查模板文件是否存在
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"模板文件不存在: {template_path}")
    
    # 检查目标路径是否存在
    if not os.path.exists(target_path):
        raise FileNotFoundError(f"目标路径不存在: {target_path}")
    
    # 加载模板工作簿
    template_wb = load_workbook(template_path)
    template_ws = template_wb.active
    
    # 1. 提取模板中第一行的样式（标题行）
    template_header_styles = {}
    for col_idx in range(1, template_ws.max_column + 1):
        cell = template_ws.cell(row=1, column=col_idx)
        col_name = cell.value
        if col_name is not None:
            # 使用辅助函数复制样式对象，避免StyleProxy问题
            template_header_styles[col_name] = {
                'alignment': copy_alignment(cell.alignment),
                'font': copy_font(cell.font),
                'fill': copy_fill(cell.fill)
            }
    
    # 2. 提取模板中第二行的样式（数据行样式，按列名匹配）
    template_data_styles = {}
    if template_ws.max_row >= 2:
        for col_idx in range(1, template_ws.max_column + 1):
            cell = template_ws.cell(row=2, column=col_idx)
            # 获取该列对应的列名（从第一行获取）
            col_name = template_ws.cell(row=1, column=col_idx).value
            if col_name is not None:
                # 使用辅助函数复制样式对象，按列名存储
                template_data_styles[col_name] = {
                    'alignment': copy_alignment(cell.alignment),
                    'font': copy_font(cell.font),
                    'fill': copy_fill(cell.fill)
                }
    
    # 3. 提取模板中每列的列宽（按列名映射）
    template_column_widths_by_name = {}
    for col_idx in range(1, template_ws.max_column + 1):
        cell = template_ws.cell(row=1, column=col_idx)
        col_name = cell.value
        if col_name is not None:
            col_letter = get_column_letter(col_idx)
            template_column_widths_by_name[col_name] = template_ws.column_dimensions[col_letter].width
    
    # 4. 提取模板第二行的行高（用于所有行）
    template_row_height = None
    if template_ws.max_row >= 2:
        template_row_height = template_ws.row_dimensions[2].height  # 第二行行高（用于所有行）
    
    # 判断目标路径是文件还是文件夹
    if os.path.isfile(target_path):
        # 如果是单个文件，检查是否是Excel文件
        if target_path.lower().endswith(('.xlsx', '.xls')):
            excel_files = [target_path]
        else:
            print(f"目标路径不是Excel文件: {target_path}")
            return
    elif os.path.isdir(target_path):
        # 如果是文件夹，获取所有Excel文件
        excel_files = glob.glob(os.path.join(target_path, "*.xlsx"))
        if not excel_files:
            print(f"未找到Excel文件在路径: {target_path}")
            return
    else:
        print(f"目标路径既不是文件也不是文件夹: {target_path}")
        return
    
    print(f"找到 {len(excel_files)} 个Excel文件，开始格式化...")
    
    for file_path in excel_files:
        try:
            # 加载目标工作簿
            wb = load_workbook(file_path)
            ws = wb.active
            
            # 获取目标文件的第一行（列名）
            target_columns = []
            for col_idx in range(1, ws.max_column + 1):
                cell = ws.cell(row=1, column=col_idx)
                target_columns.append(cell.value)
            
            # 4. 应用标题行样式（按列名匹配）
            for col_idx in range(1, ws.max_column + 1):
                col_name = target_columns[col_idx - 1]
                if col_name is not None:
                    # 尝试在模板中查找该列名
                    if col_name in template_header_styles:
                        style = template_header_styles[col_name]
                        cell = ws.cell(row=1, column=col_idx)
                        cell.alignment = style['alignment']
                        cell.font = style['font']
                        cell.fill = style['fill']
                    else:
                        # 如果模板中没有该列名，使用默认标题样式
                        ws.cell(row=1, column=col_idx).alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)
                        ws.cell(row=1, column=col_idx).font = Font(bold=True)
                        ws.cell(row=1, column=col_idx).fill = PatternFill(start_color="DDDDDD", end_color="DDDDDD", fill_type="solid")
            
            # 5. 应用数据行样式（第二行及以下，按列名匹配模板第二行的样式）
            for row in range(2, ws.max_row + 1):
                for col_idx in range(1, ws.max_column + 1):
                    col_name = target_columns[col_idx - 1]
                    cell = ws.cell(row=row, column=col_idx)
                    # 按列名匹配模板第二行的样式
                    if col_name is not None and col_name in template_data_styles:
                        style = template_data_styles[col_name]
                        cell.alignment = style['alignment']
                        cell.font = style['font']
                        cell.fill = style['fill']
                    else:
                        # 如果模板中没有该列名，使用默认数据行样式
                        cell.alignment = Alignment(horizontal='center', vertical='center')
                        cell.font = Font()
                        cell.fill = PatternFill()
            
            # 6. 应用行高（所有行都使用模板第二行的行高）
            if template_row_height is not None:
                for row in range(1, ws.max_row + 1):
                    ws.row_dimensions[row].height = template_row_height
            
            # 7. 应用列宽（按列名匹配）
            for col_idx in range(1, ws.max_column + 1):
                col_letter = get_column_letter(col_idx)
                col_name = target_columns[col_idx - 1]
                
                # 如果模板中有该列名，使用模板对应列名的列宽
                if col_name is not None and col_name in template_column_widths_by_name:
                    ws.column_dimensions[col_letter].width = template_column_widths_by_name[col_name]
                else:
                    # 如果模板中没有该列名，计算列宽
                    max_width = 10  # 默认最小宽度
                    for row_idx in range(2, ws.max_row + 1):
                        cell_value = ws.cell(row=row_idx, column=col_idx).value
                        if cell_value:
                            cell_width = len(str(cell_value))
                            max_width = max(max_width, cell_width)
                    ws.column_dimensions[col_letter].width = max_width + 2
            
            # 8. 冻结首行
            ws.freeze_panes = 'A2'
            
            # 保存修改
            wb.save(file_path)
            print(f"已格式化: {os.path.basename(file_path)}")
            
        except Exception as e:
            print(f"处理文件 {os.path.basename(file_path)} 时出错: {str(e)}")
    
    print(f"所有Excel文件格式化完成! 处理了 {len(excel_files)} 个文件")

# 使用示例
if __name__ == "__main__":
    # 设置命令行参数
    parser = argparse.ArgumentParser(
        description='使用模板Excel文件的格式设置来批量调整指定文件夹或单个Excel文件',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
使用示例:
  # 使用默认模板文件格式化单个文件
  python deal_with_excel.py "data_out copy/output_step_20260115_004000_60.xlsx"
  
  # 使用默认模板文件格式化文件夹中的所有Excel文件
  python deal_with_excel.py "data_out copy"
  
  # 指定模板文件格式化单个文件
  python deal_with_excel.py "data_out copy/output_step_20260115_004000_60.xlsx" --template "output.xlsx"
  
  # 指定模板文件格式化文件夹
  python deal_with_excel.py "data_out copy" --template "output.xlsx"
        '''
    )
    
    parser.add_argument(
        'target_path',
        type=str,
        help='需要格式化的Excel文件路径（可以是单个文件或文件夹）'
    )
    
    parser.add_argument(
        '--template',
        type=str,
        default='output.xlsx',
        help='模板Excel文件路径（默认: output.xlsx）'
    )
    
    # 解析参数
    args = parser.parse_args()
    
    # 运行格式化
    format_excel_files_with_template(args.template, args.target_path)